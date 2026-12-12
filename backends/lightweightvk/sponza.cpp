/// LightweightVK Sponza and Bistro renderers using vertex inputs, bindless textures, and device-addressed push constants.
///
/// Uncompressed textures generate mips through cmdGenerateMipmap, while Bistro's compressed BC textures upload all levels together.
/// Shadow map and post-processing transitions travel through lvk Dependencies.
/// Bistro's gpu variant runs a compute culling pass into indirect argument buffers drawn with chunked cmdDrawIndexedIndirect calls.

#include "tests.h"

#include <nab/tests/bistro.h>
#include <nab/tests/sponza.h>

#include <bistro_csCull.h>
#include <bistro_fsMasked.h>
#include <bistro_fsOpaque.h>
#include <bistro_vsMain.h>
#include <post_fsBloomDown.h>
#include <post_fsBloomUp.h>
#include <post_fsComposite.h>
#include <post_fsGtao.h>
#include <post_vsFullscreen.h>
#include <sponza_fsMasked.h>
#include <sponza_fsOpaque.h>
#include <sponza_fsShadow.h>
#include <sponza_fsSky.h>
#include <sponza_vsFullscreen.h>
#include <sponza_vsMain.h>
#include <sponza_vsShadow.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace nab::lvkb {

	namespace {

		// Must match PushData in shaders/sponza.slang.
		struct ScenePush {
			uint64_t frame = 0;
			uint64_t materials = 0;
			uint32_t material = 0;
			uint32_t shadow_map = 0;
			uint32_t material_sampler = 0;
			uint32_t shadow_sampler = 0;
			uint32_t sky = 0;
			uint32_t padding = 0;
		};
		static_assert(sizeof(ScenePush) == 40);

		// Must match PostPush in shaders/scene_post.slang.
		struct PostPush {
			uint64_t frame = 0;
			uint32_t padding[2] = { };
			uint32_t inputs[4] = { }; // bindless indices
			uint32_t linear_sampler = 0;
			uint32_t padding2[3] = { };
			float params[4] = { };
		};
		static_assert(sizeof(PostPush) == 64);

		// Must match PushData in shaders/bistro.slang.
		struct BistroPush {
			uint64_t frame = 0;
			uint64_t materials = 0;
			uint64_t draw_materials = 0;
			uint32_t shadow_map = 0;
			uint32_t material_sampler = 0;
			uint32_t shadow_sampler = 0;
			uint32_t sky = 0;
		};
		static_assert(sizeof(BistroPush) == 40);

		// Must match CullPush in shaders/bistro_cull.slang.
		struct CullPush {
			uint64_t frame = 0;
			uint64_t draws = 0;
			uint64_t shadow_arguments = 0;
			uint64_t opaque_arguments = 0;
			uint64_t masked_arguments = 0;
			uint32_t draw_count = 0;
			uint32_t padding = 0;
		};
		static_assert(sizeof(CullPush) == 48);

		constexpr uint32_t kBloomLevels = 6;

		enum class VertexLayout {
			FULL,
			POSITION_ONLY,
			NONE,
		};

		enum class DepthMode {
			WRITE,
			NONE,
		};

		enum class ColorLoadMode {
			CLEAR,
			DONT_CARE,
		};

		struct RenderPassTargets {
			lvk::TextureHandle color;
			lvk::TextureHandle resolve;
			lvk::TextureHandle secondary_color;
			lvk::TextureHandle secondary_resolve;
			lvk::TextureHandle depth;
			std::array<float, 4> clear_color = { 0.0f, 0.0f, 0.0f, 1.0f };
			ColorLoadMode color_load = ColorLoadMode::CLEAR;
		};

		struct PipelineSpec {
			lvk::ShaderModuleHandle vertex_shader;
			lvk::ShaderModuleHandle fragment_shader;
			VertexLayout vertex_layout = VertexLayout::FULL;
			lvk::Format color_format = lvk::Format_RGBA_F16;
			DepthMode depth_mode = DepthMode::WRITE;
			uint32_t sample_count = 1;
			uint32_t color_count = 1;
		};

		struct PostPass {
			PostPush push { };
			std::array<lvk::TextureHandle, 4> inputs { };
			lvk::RenderPipelineHandle pipeline;
			lvk::TextureHandle target;
			uint32_t width = 0;
			uint32_t height = 0;
			uint32_t input_count = 0;
		};

		struct PostPassSpec {
			lvk::RenderPipelineHandle pipeline;
			lvk::TextureHandle target;
			uint32_t width = 0;
			uint32_t height = 0;
			float texel_width = 0.0f;
			float texel_height = 0.0f;
		};

		struct SponzaTest final : Test {
			Context& context;
			sponza::Config config;
			Frames frames;
			std::vector<scene::Draw> draws;
			uint32_t opaque = 0;
			ScenePush push { };
			std::vector<lvk::Holder<lvk::TextureHandle>> textures;
			lvk::Holder<lvk::BufferHandle> vertices;
			lvk::Holder<lvk::BufferHandle> indices;
			lvk::Holder<lvk::BufferHandle> constants;
			lvk::Holder<lvk::BufferHandle> materials;
			lvk::Holder<lvk::TextureHandle> shadow_color;
			lvk::Holder<lvk::TextureHandle> shadow_depth;
			lvk::Holder<lvk::TextureHandle> color;
			lvk::Holder<lvk::TextureHandle> depth;
			lvk::Holder<lvk::SamplerHandle> material_sampler;
			lvk::Holder<lvk::SamplerHandle> shadow_sampler;
			lvk::Holder<lvk::ShaderModuleHandle> main_vertex_shader;
			lvk::Holder<lvk::ShaderModuleHandle> shadow_vertex_shader;
			lvk::Holder<lvk::ShaderModuleHandle> shadow_fragment_shader;
			lvk::Holder<lvk::ShaderModuleHandle> opaque_fragment_shader;
			lvk::Holder<lvk::ShaderModuleHandle> masked_fragment_shader;
			lvk::Holder<lvk::RenderPipelineHandle> shadow_pipeline;
			lvk::Holder<lvk::RenderPipelineHandle> opaque_pipeline;
			lvk::Holder<lvk::RenderPipelineHandle> masked_pipeline;
			lvk::Holder<lvk::TextureHandle> sky;
			lvk::Holder<lvk::TextureHandle> hdr;
			lvk::Holder<lvk::TextureHandle> hdr_msaa;
			lvk::Holder<lvk::TextureHandle> ambient;
			lvk::Holder<lvk::TextureHandle> ambient_msaa;
			lvk::Holder<lvk::TextureHandle> ao;
			std::array<lvk::Holder<lvk::TextureHandle>, kBloomLevels> bloom_down;
			std::array<lvk::Holder<lvk::TextureHandle>, kBloomLevels> bloom_up; // last up level aliases last down level
			std::array<std::array<uint32_t, 2>, kBloomLevels> bloom_size { };
			lvk::Holder<lvk::SamplerHandle> post_sampler;
			std::vector<PostPass> post_passes;
			lvk::Holder<lvk::ShaderModuleHandle> fullscreen_vertex_shader;
			lvk::Holder<lvk::ShaderModuleHandle> sky_fragment_shader;
			lvk::Holder<lvk::ShaderModuleHandle> post_vertex_shader;
			lvk::Holder<lvk::ShaderModuleHandle> post_composite_shader;
			lvk::Holder<lvk::ShaderModuleHandle> post_gtao_shader;
			lvk::Holder<lvk::ShaderModuleHandle> post_down_shader;
			lvk::Holder<lvk::ShaderModuleHandle> post_up_shader;
			lvk::Holder<lvk::RenderPipelineHandle> sky_pipeline;
			lvk::Holder<lvk::RenderPipelineHandle> gtao_pipeline;
			lvk::Holder<lvk::RenderPipelineHandle> down_pipeline;
			lvk::Holder<lvk::RenderPipelineHandle> up_pipeline;
			lvk::Holder<lvk::RenderPipelineHandle> composite_pipeline;
			sponza::FrameConstants frame_constants { };
			std::vector<uint32_t> shadow_list;
			std::vector<uint32_t> main_list;
			CullPush cull_push { };
			BistroPush gpu_driven_push { };
			lvk::Holder<lvk::BufferHandle> cull_draws;
			lvk::Holder<lvk::BufferHandle> draw_materials;
			lvk::Holder<lvk::BufferHandle> shadow_arguments;
			lvk::Holder<lvk::BufferHandle> opaque_arguments;
			lvk::Holder<lvk::BufferHandle> masked_arguments;
			lvk::Holder<lvk::ShaderModuleHandle> cull_compute_shader;
			lvk::Holder<lvk::ShaderModuleHandle> gpu_driven_vertex_shader;
			lvk::Holder<lvk::ShaderModuleHandle> gpu_driven_opaque_shader;
			lvk::Holder<lvk::ShaderModuleHandle> gpu_driven_masked_shader;
			lvk::Holder<lvk::ComputePipelineHandle> cull_pipeline;
			lvk::Holder<lvk::RenderPipelineHandle> gpu_driven_opaque_pipeline;
			lvk::Holder<lvk::RenderPipelineHandle> gpu_driven_masked_pipeline;
			uint32_t cull_groups = 0;
			bool cpu_culled = false;
			bool gpu_driven = false;

			SponzaTest(Context& owner_context, const Params& params, sponza::RasterScene which);

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static lvk::Format lvk_format_from_vk(uint32_t vk_format);
	[[nodiscard]] static lvk::Holder<lvk::TextureHandle> create_post_target(Context& context, lvk::Format format, uint32_t width, uint32_t height, const char* debug_name);
	[[nodiscard]] static lvk::Holder<lvk::RenderPipelineHandle> create_scene_pipeline(Context& context, const PipelineSpec& spec);
	static void upload_scene_textures(SponzaTest& test, const scene::Scene& scene_data);
	static void upload_scene_buffers(SponzaTest& test, scene::Scene& scene_data, const sponza::FrameConstants& constants_data);
	static void create_scene_targets(SponzaTest& test);
	static void create_post_targets(SponzaTest& test);
	static void create_sky_and_samplers(SponzaTest& test, const scene::Texture& sky_texture);
	static void create_geometry_pipelines(SponzaTest& test);
	static void create_post_pipelines(SponzaTest& test);
	static void append_post_pass(SponzaTest& test, const PostPassSpec& spec, const std::vector<lvk::TextureHandle>& inputs, const std::vector<lvk::TextureHandle>& dependencies);
	static void build_post_passes(SponzaTest& test);
	static void create_gpu_driven_buffers(SponzaTest& test, const scene::Scene& scene_data);
	static void create_gpu_driven_pipelines(SponzaTest& test);
	static void begin_render_pass(lvk::ICommandBuffer& command_buffer, const RenderPassTargets& targets, const lvk::Dependencies& dependencies);
	static void record_indirect_draws(const Context& context, lvk::ICommandBuffer& command_buffer, lvk::BufferHandle arguments_buffer, uint32_t draw_count);
	static void record_gpu_cull_pass(const SponzaTest& test, lvk::ICommandBuffer& command_buffer);
	static void record_shadow_pass(const SponzaTest& test, lvk::ICommandBuffer& command_buffer, const ScenePush& push);
	static void record_main_pass(const SponzaTest& test, lvk::ICommandBuffer& command_buffer, ScenePush push);
	static void record_post_passes(SponzaTest& test, lvk::ICommandBuffer& command_buffer);
	static void validate_invariants(const SponzaTest& test);

	std::unique_ptr<Test> create_sponza(Context& context, const Params& params) {
		validate_invariants(context);

		std::unique_ptr<Test> created = std::make_unique<SponzaTest>(context, params, sponza::RasterScene::sponza);

		NAB_ASSERT(created != nullptr, "created sponza test must be non-null");
		return created;
	}

	std::unique_ptr<Test> create_bistro(Context& context, const Params& params) {
		validate_invariants(context);

		std::unique_ptr<Test> created = std::make_unique<SponzaTest>(context, params, sponza::RasterScene::bistro);

		NAB_ASSERT(created != nullptr, "created bistro test must be non-null");
		return created;
	}

	SponzaTest::SponzaTest(Context& owner_context, const Params& params, sponza::RasterScene which) : context(owner_context), config(sponza::parse(params, which)), frames(owner_context) {
		validate_invariants(context);

		gpu_driven = which == sponza::RasterScene::bistro && bistro::parse_variant(params) == bistro::Variant::gpu;
		cpu_culled = which == sponza::RasterScene::bistro && !gpu_driven;
		if (config.samples > 1 && (context.lvk_context->getFramebufferMSAABitMask() & config.samples) == 0) { throw Unsupported(std::format("device does not support {}x MSAA", config.samples)); }
		sponza::Loaded loaded = sponza::load(which, config);
		draws = loaded.scene.draws;
		opaque = loaded.scene.opaque_draws;
		frame_constants = loaded.constants;
		shadow_list.reserve(draws.size());
		main_list.reserve(draws.size());
		for (uint32_t i = 0; i < draws.size(); ++i) {
			shadow_list.push_back(i);
			main_list.push_back(i);
		}

		upload_scene_textures(*this, loaded.scene);
		upload_scene_buffers(*this, loaded.scene, loaded.constants);
		create_scene_targets(*this);
		create_post_targets(*this);
		create_sky_and_samplers(*this, loaded.sky);
		create_geometry_pipelines(*this);
		create_post_pipelines(*this);
		push = {
			.frame = context.lvk_context->gpuAddress(constants),
			.materials = context.lvk_context->gpuAddress(materials),
			.material = 0,
			.shadow_map = shadow_color.index(),
			.material_sampler = material_sampler.index(),
			.shadow_sampler = shadow_sampler.index(),
			.sky = sky.index(),
		};
		build_post_passes(*this);
		if (gpu_driven) {
			create_gpu_driven_buffers(*this, loaded.scene);
			create_gpu_driven_pipelines(*this);
		}

		validate_invariants(*this);
	}

	FrameResult SponzaTest::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> sample = acquire_frame(frames, index)) { result.gpu.push_back(*sample); }
		const auto start_time = std::chrono::steady_clock::now();

		if (cpu_culled) { bistro::cull_cpu(frame_constants, draws, shadow_list, main_list); }
		lvk::ICommandBuffer& command_buffer = begin_frame(frames);
		if (gpu_driven) { record_gpu_cull_pass(*this, command_buffer); }
		record_shadow_pass(*this, command_buffer, push);
		record_main_pass(*this, command_buffer, push);
		record_post_passes(*this, command_buffer);
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		validate_invariants(*this);
		return result;
	}

	std::vector<GpuSample> SponzaTest::drain() {
		validate_invariants(*this);

		std::vector<GpuSample> samples = drain_frames(frames);

		validate_invariants(*this);
		return samples;
	}

	nab::Image SponzaTest::readback() {
		validate_invariants(*this);

		nab::Image image = read_texture(context, color, config.width, config.height);

		NAB_ASSERT(image.width == config.width, "readback image width must match target width");
		NAB_ASSERT(image.height == config.height, "readback image height must match target height");
		return image;
	}

	// --- helpers ---

	struct FormatMapping {
		uint32_t vk_format;
		lvk::Format lvk_format;
	};

	// KTX2 names formats by VkFormat; map the BC formats and RGBA16F sky supported by lvk.
	static constexpr std::array<FormatMapping, 9> kVkFormatMap = { {
		{ 133, lvk::Format_BC1_RGBA }, // VK_FORMAT_BC1_RGBA_UNORM_BLOCK
		{ 134, lvk::Format_BC1_SRGBA },
		{ 135, lvk::Format_BC2_RGBA },
		{ 136, lvk::Format_BC2_SRGBA },
		{ 137, lvk::Format_BC3_RGBA },
		{ 138, lvk::Format_BC3_SRGBA },
		{ 145, lvk::Format_BC7_RGBA }, // VK_FORMAT_BC7_UNORM_BLOCK
		{ 146, lvk::Format_BC7_SRGBA },
		{ 97, lvk::Format_RGBA_F16 }, // VK_FORMAT_R16G16B16A16_SFLOAT
	} };
	static_assert(kVkFormatMap.size() == 9);

	static lvk::Format lvk_format_from_vk(uint32_t vk_format) {
		NAB_ASSERT(vk_format != 0, "VkFormat must not be VK_FORMAT_UNDEFINED");

		for (const FormatMapping& entry : kVkFormatMap) {
			if (entry.vk_format == vk_format) {
				NAB_ASSERT(entry.lvk_format != lvk::Format_Invalid, "mapped lvk format must not be invalid");
				return entry.lvk_format;
			}
		}
		throw std::runtime_error(std::format("no lvk format mapped for VkFormat {}", vk_format));
	}

	static lvk::Holder<lvk::TextureHandle> create_post_target(Context& context, lvk::Format format, uint32_t width, uint32_t height, const char* debug_name) {
		validate_invariants(context);
		NAB_ASSERT(width > 0, "post-processing target width must be positive");
		NAB_ASSERT(height > 0, "post-processing target height must be positive");

		lvk::Result result;
		auto texture = context.lvk_context->createTexture({ .format = format, .dimensions = { width, height, 1 }, .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled }, debug_name, &result);
		check_result(result, "createTexture");

		NAB_ASSERT(texture.valid(), "created post-processing target must be initialized");
		return texture;
	}

	static lvk::Holder<lvk::RenderPipelineHandle> create_scene_pipeline(Context& context, const PipelineSpec& spec) {
		validate_invariants(context);
		NAB_ASSERT(spec.vertex_shader.valid(), "pipeline vertex shader must be initialized");
		NAB_ASSERT(spec.fragment_shader.valid(), "pipeline fragment shader must be initialized");
		NAB_ASSERT(spec.color_count >= 1, "pipeline must specify at least one color attachment");
		NAB_ASSERT(spec.color_count <= lvk::LVK_MAX_COLOR_ATTACHMENTS, "pipeline color count exceeds attachment limit");

		lvk::VertexInput input;
		if (spec.vertex_layout != VertexLayout::NONE) {
			input.attributes[0] = {
				.location = 0,
				.binding = 0,
				.format = lvk::VertexFormat_Float3,
				.offset = offsetof(scene::Vertex, position),
			};
			input.inputBindings[0].stride = sizeof(scene::Vertex);
		}
		if (spec.vertex_layout == VertexLayout::FULL) {
			input.attributes[1] = {
				.location = 1,
				.binding = 0,
				.format = lvk::VertexFormat_Float3,
				.offset = offsetof(scene::Vertex, normal),
			};
			input.attributes[2] = {
				.location = 2,
				.binding = 0,
				.format = lvk::VertexFormat_Float4,
				.offset = offsetof(scene::Vertex, tangent),
			};
			input.attributes[3] = {
				.location = 3,
				.binding = 0,
				.format = lvk::VertexFormat_Float2,
				.offset = offsetof(scene::Vertex, uv),
			};
		}
		lvk::RenderPipelineDesc pipeline_descriptor {
			.vertexInput = input,
			.smVert = spec.vertex_shader,
			.smFrag = spec.fragment_shader,
		};
		for (uint32_t k = 0; k < spec.color_count; ++k) { pipeline_descriptor.color[k].format = spec.color_format; }
		pipeline_descriptor.depthFormat = spec.depth_mode == DepthMode::NONE ? lvk::Format_Invalid : lvk::Format_Z_F32;
		pipeline_descriptor.samplesCount = spec.sample_count;
		lvk::Result result;
		auto pipeline = context.lvk_context->createRenderPipeline(pipeline_descriptor, &result);
		check_result(result, "createRenderPipeline");

		NAB_ASSERT(pipeline.valid(), "created scene render pipeline must be initialized");
		return pipeline;
	}

	static void upload_scene_textures(SponzaTest& test, const scene::Scene& scene_data) {
		validate_invariants(test.context);
		NAB_ASSERT(test.textures.empty(), "scene textures must not be uploaded twice");

		lvk::Result result;
		std::vector<lvk::TextureHandle> need_mips;
		test.textures.reserve(scene_data.textures.size());
		for (const scene::Texture& texture_data : scene_data.textures) {
			if (texture_data.compressed()) {
				const lvk::Format format = lvk_format_from_vk(texture_data.vk_format);
				if (!test.context.lvk_context->supportsTextureFormat(format)) { throw Unsupported(std::format("device can't sample VkFormat {} textures", texture_data.vk_format)); }
				// Pack mip levels back to back in lvk's expected upload layout.
				std::vector<uint8_t> packed;
				for (const std::vector<uint8_t>& level : texture_data.levels) { packed.insert(packed.end(), level.begin(), level.end()); }
				const auto mip_count = static_cast<uint32_t>(texture_data.levels.size());
				test.textures.push_back(test.context.lvk_context->createTexture({ .format = format, .dimensions = { texture_data.width, texture_data.height, 1 }, .usage = lvk::TextureUsageBits_Sampled, .numMipLevels = mip_count, .data = packed.data(), .dataNumMipLevels = mip_count }, "nab bistro texture", &result));
				check_result(result, "createTexture");
				continue;
			}
			const uint32_t mip_count = scene::mip_count(texture_data.width, texture_data.height);
			test.textures.push_back(test.context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { texture_data.width, texture_data.height, 1 }, .usage = lvk::TextureUsageBits_Sampled, .numMipLevels = mip_count, .data = texture_data.rgba.data(), .generateMipmaps = false }, "nab sponza texture", &result));
			check_result(result, "createTexture");
			if (mip_count > 1) { need_mips.push_back(test.textures.back()); }
		}
		if (!need_mips.empty()) {
			lvk::ICommandBuffer& command_buffer = test.context.lvk_context->acquireCommandBuffer();
			for (const lvk::TextureHandle texture : need_mips) { command_buffer.cmdGenerateMipmap(texture); }
			test.context.lvk_context->wait(test.context.lvk_context->submit(command_buffer));
		}

		NAB_ASSERT(test.textures.size() == scene_data.textures.size(), "uploaded texture count must match scene textures");
	}

	static void upload_scene_buffers(SponzaTest& test, scene::Scene& scene_data, const sponza::FrameConstants& constants_data) {
		validate_invariants(test.context);
		NAB_ASSERT(!scene_data.vertices.empty(), "scene vertex list must be non-empty");
		NAB_ASSERT(!scene_data.indices.empty(), "scene index list must be non-empty");
		NAB_ASSERT(!scene_data.materials.empty(), "scene material list must be non-empty");

		// Replace material texture indices with lvk's bindless texture indices.
		for (scene::Material& material : scene_data.materials) {
			material.base_color_texture = test.textures[material.base_color_texture].index();
			material.normal_texture = test.textures[material.normal_texture].index();
			material.metal_rough_texture = test.textures[material.metal_rough_texture].index();
			material.emissive_texture = test.textures[material.emissive_texture].index();
		}
		test.vertices = create_device_buffer(test.context, scene_data.vertices.size() * sizeof(scene::Vertex), scene_data.vertices.data(), lvk::BufferUsageBits_Vertex);
		test.indices = create_device_buffer(test.context, scene_data.indices.size() * sizeof(uint32_t), scene_data.indices.data(), lvk::BufferUsageBits_Index);
		test.constants = create_device_buffer(test.context, sizeof(constants_data), &constants_data);
		test.materials = create_device_buffer(test.context, scene_data.materials.size() * sizeof(scene::Material), scene_data.materials.data());

		NAB_ASSERT(test.vertices.valid(), "scene vertex buffer must be initialized");
		NAB_ASSERT(test.materials.valid(), "scene materials buffer must be initialized");
	}

	static void create_scene_targets(SponzaTest& test) {
		validate_invariants(test.context);
		NAB_ASSERT(test.config.width > 0, "scene target width must be positive");
		NAB_ASSERT(test.config.height > 0, "scene target height must be positive");
		NAB_ASSERT(test.config.shadow_size > 0, "shadow map extent must be positive");

		lvk::Result result;
		test.shadow_color = test.context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { test.config.shadow_size, test.config.shadow_size, 1 }, .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled }, "nab shadow map", &result);
		check_result(result, "createTexture");
		test.shadow_depth = test.context.lvk_context->createTexture({ .format = lvk::Format_Z_F32, .dimensions = { test.config.shadow_size, test.config.shadow_size, 1 }, .usage = lvk::TextureUsageBits_Attachment }, "nab shadow depth", &result);
		check_result(result, "createTexture");
		test.color = test.context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { test.config.width, test.config.height, 1 }, .usage = lvk::TextureUsageBits_Attachment }, "nab target", &result);
		check_result(result, "createTexture");
		test.depth = test.context.lvk_context->createTexture({ .format = lvk::Format_Z_F32, .dimensions = { test.config.width, test.config.height, 1 }, .numSamples = test.config.samples, .usage = lvk::TextureUsageBits_Attachment }, "nab depth", &result);
		check_result(result, "createTexture");
		if (test.config.samples > 1) {
			test.hdr_msaa = test.context.lvk_context->createTexture({ .format = lvk::Format_RGBA_F16, .dimensions = { test.config.width, test.config.height, 1 }, .numSamples = test.config.samples, .usage = lvk::TextureUsageBits_Attachment }, "nab radiance samples", &result);
			check_result(result, "createTexture");
			test.ambient_msaa = test.context.lvk_context->createTexture({ .format = lvk::Format_RGBA_F16, .dimensions = { test.config.width, test.config.height, 1 }, .numSamples = test.config.samples, .usage = lvk::TextureUsageBits_Attachment }, "nab ambient samples", &result);
			check_result(result, "createTexture");
		}

		NAB_ASSERT(test.shadow_color.valid(), "shadow color target must be initialized");
		NAB_ASSERT(test.color.valid(), "final output color target must be initialized");
	}

	static void create_post_targets(SponzaTest& test) {
		validate_invariants(test.context);
		NAB_ASSERT(test.config.width > 0, "post target width must be positive");
		NAB_ASSERT(test.config.height > 0, "post target height must be positive");

		test.hdr = create_post_target(test.context, lvk::Format_RGBA_F16, test.config.width, test.config.height, "nab radiance");
		test.ambient = create_post_target(test.context, lvk::Format_RGBA_F16, test.config.width, test.config.height, "nab ambient");
		test.ao = create_post_target(test.context, lvk::Format_RGBA_UN8, test.config.width, test.config.height, "nab ambient occlusion");
		for (uint32_t i = 0; i < kBloomLevels; ++i) {
			test.bloom_size[i] = { std::max(test.config.width >> (i + 1), 1u), std::max(test.config.height >> (i + 1), 1u) };
			test.bloom_down[i] = create_post_target(test.context, lvk::Format_RGBA_F16, test.bloom_size[i][0], test.bloom_size[i][1], "nab bloom down");
			if (i + 1 < kBloomLevels) { test.bloom_up[i] = create_post_target(test.context, lvk::Format_RGBA_F16, test.bloom_size[i][0], test.bloom_size[i][1], "nab bloom up"); }
		}

		NAB_ASSERT(test.hdr.valid(), "HDR radiance target must be initialized");
		NAB_ASSERT(test.ao.valid(), "ambient occlusion target must be initialized");
	}

	static void create_sky_and_samplers(SponzaTest& test, const scene::Texture& sky_texture) {
		validate_invariants(test.context);
		NAB_ASSERT(!sky_texture.levels.empty(), "sky texture must provide at least one mip level");

		lvk::Result result;
		std::vector<uint8_t> packed_sky;
		for (const std::vector<uint8_t>& level : sky_texture.levels) { packed_sky.insert(packed_sky.end(), level.begin(), level.end()); }
		const auto sky_mip_count = static_cast<uint32_t>(sky_texture.levels.size());
		test.sky = test.context.lvk_context->createTexture({ .format = lvk_format_from_vk(sky_texture.vk_format), .dimensions = { sky_texture.width, sky_texture.height, 1 }, .usage = lvk::TextureUsageBits_Sampled, .numMipLevels = sky_mip_count, .data = packed_sky.data(), .dataNumMipLevels = sky_mip_count }, "nab sky", &result);
		check_result(result, "createTexture");
		test.post_sampler = test.context.lvk_context->createSampler({ .minFilter = lvk::SamplerFilter_Linear, .magFilter = lvk::SamplerFilter_Linear, .wrapU = lvk::SamplerWrap_Clamp, .wrapV = lvk::SamplerWrap_Clamp, .wrapW = lvk::SamplerWrap_Clamp }, &result);
		check_result(result, "createSampler");
		test.material_sampler = test.context.lvk_context->createSampler({ .minFilter = lvk::SamplerFilter_Linear, .magFilter = lvk::SamplerFilter_Linear, .mipMap = lvk::SamplerMip_Linear, .wrapU = lvk::SamplerWrap_Repeat, .wrapV = lvk::SamplerWrap_Repeat, .wrapW = lvk::SamplerWrap_Repeat, .maxAnisotropic = sponza::kMaxAnisotropy }, &result);
		check_result(result, "createSampler");
		test.shadow_sampler = test.context.lvk_context->createSampler({ .minFilter = lvk::SamplerFilter_Nearest, .magFilter = lvk::SamplerFilter_Nearest, .wrapU = lvk::SamplerWrap_Clamp, .wrapV = lvk::SamplerWrap_Clamp, .wrapW = lvk::SamplerWrap_Clamp }, &result);
		check_result(result, "createSampler");

		NAB_ASSERT(test.sky.valid(), "sky environment texture must be initialized");
		NAB_ASSERT(test.material_sampler.valid(), "material sampler must be initialized");
	}

	static void create_geometry_pipelines(SponzaTest& test) {
		validate_invariants(test.context);

		test.shadow_vertex_shader = create_shader(test.context, sponza_vsShadow, sizeof(sponza_vsShadow), lvk::Stage_Vert);
		test.shadow_fragment_shader = create_shader(test.context, sponza_fsShadow, sizeof(sponza_fsShadow), lvk::Stage_Frag);
		test.fullscreen_vertex_shader = create_shader(test.context, sponza_vsFullscreen, sizeof(sponza_vsFullscreen), lvk::Stage_Vert);
		test.sky_fragment_shader = create_shader(test.context, sponza_fsSky, sizeof(sponza_fsSky), lvk::Stage_Frag);

		test.shadow_pipeline = create_scene_pipeline(test.context, { .vertex_shader = test.shadow_vertex_shader, .fragment_shader = test.shadow_fragment_shader, .vertex_layout = VertexLayout::POSITION_ONLY, .color_format = lvk::Format_RGBA_UN8 });
		if (!test.gpu_driven) {
			test.main_vertex_shader = create_shader(test.context, sponza_vsMain, sizeof(sponza_vsMain), lvk::Stage_Vert);
			test.opaque_fragment_shader = create_shader(test.context, sponza_fsOpaque, sizeof(sponza_fsOpaque), lvk::Stage_Frag);
			test.masked_fragment_shader = create_shader(test.context, sponza_fsMasked, sizeof(sponza_fsMasked), lvk::Stage_Frag);
			test.opaque_pipeline = create_scene_pipeline(test.context, { .vertex_shader = test.main_vertex_shader, .fragment_shader = test.opaque_fragment_shader, .vertex_layout = VertexLayout::FULL, .color_format = lvk::Format_RGBA_F16, .depth_mode = DepthMode::WRITE, .sample_count = test.config.samples, .color_count = 2 });
			test.masked_pipeline = create_scene_pipeline(test.context, { .vertex_shader = test.main_vertex_shader, .fragment_shader = test.masked_fragment_shader, .vertex_layout = VertexLayout::FULL, .color_format = lvk::Format_RGBA_F16, .depth_mode = DepthMode::WRITE, .sample_count = test.config.samples, .color_count = 2 });
		}
		test.sky_pipeline = create_scene_pipeline(test.context, { .vertex_shader = test.fullscreen_vertex_shader, .fragment_shader = test.sky_fragment_shader, .vertex_layout = VertexLayout::NONE, .color_format = lvk::Format_RGBA_F16, .depth_mode = DepthMode::WRITE, .sample_count = test.config.samples, .color_count = 2 });

		NAB_ASSERT(test.shadow_pipeline.valid(), "shadow pipeline must be initialized");
		NAB_ASSERT(test.sky_pipeline.valid(), "sky pipeline must be initialized");
	}

	static void create_post_pipelines(SponzaTest& test) {
		validate_invariants(test.context);

		test.post_vertex_shader = create_shader(test.context, post_vsFullscreen, sizeof(post_vsFullscreen), lvk::Stage_Vert);
		test.post_composite_shader = create_shader(test.context, post_fsComposite, sizeof(post_fsComposite), lvk::Stage_Frag);
		test.post_gtao_shader = create_shader(test.context, post_fsGtao, sizeof(post_fsGtao), lvk::Stage_Frag);
		test.post_down_shader = create_shader(test.context, post_fsBloomDown, sizeof(post_fsBloomDown), lvk::Stage_Frag);
		test.post_up_shader = create_shader(test.context, post_fsBloomUp, sizeof(post_fsBloomUp), lvk::Stage_Frag);

		test.gtao_pipeline = create_scene_pipeline(test.context, { .vertex_shader = test.post_vertex_shader, .fragment_shader = test.post_gtao_shader, .vertex_layout = VertexLayout::NONE, .color_format = lvk::Format_RGBA_UN8, .depth_mode = DepthMode::NONE });
		test.down_pipeline = create_scene_pipeline(test.context, { .vertex_shader = test.post_vertex_shader, .fragment_shader = test.post_down_shader, .vertex_layout = VertexLayout::NONE, .color_format = lvk::Format_RGBA_F16, .depth_mode = DepthMode::NONE });
		test.up_pipeline = create_scene_pipeline(test.context, { .vertex_shader = test.post_vertex_shader, .fragment_shader = test.post_up_shader, .vertex_layout = VertexLayout::NONE, .color_format = lvk::Format_RGBA_F16, .depth_mode = DepthMode::NONE });
		test.composite_pipeline = create_scene_pipeline(test.context, { .vertex_shader = test.post_vertex_shader, .fragment_shader = test.post_composite_shader, .vertex_layout = VertexLayout::NONE, .color_format = lvk::Format_RGBA_UN8, .depth_mode = DepthMode::NONE });

		NAB_ASSERT(test.gtao_pipeline.valid(), "GTAO pipeline must be initialized");
		NAB_ASSERT(test.composite_pipeline.valid(), "composite pipeline must be initialized");
	}

	static void append_post_pass(SponzaTest& test, const PostPassSpec& spec, const std::vector<lvk::TextureHandle>& inputs, const std::vector<lvk::TextureHandle>& dependencies) {
		NAB_ASSERT(spec.pipeline.valid(), "post pass pipeline must be initialized");
		NAB_ASSERT(spec.target.valid(), "post pass render target must be initialized");
		NAB_ASSERT(inputs.size() <= 4, "post pass accepts at most four shader inputs");
		NAB_ASSERT(dependencies.size() <= 4, "post pass accepts at most four dependency textures");

		PostPass pass{
		.push = {
			.frame = test.context.lvk_context->gpuAddress(test.constants),
			.linear_sampler = test.post_sampler.index(),
			.params = {
				spec.texel_width,
				spec.texel_height,
				static_cast<float>(spec.width),
				static_cast<float>(spec.height),
			},
		},
		.pipeline = spec.pipeline,
		.target = spec.target,
		.width = spec.width,
		.height = spec.height,
		.input_count = static_cast<uint32_t>(dependencies.size()),
	};
		for (uint32_t k = 0; k < 4; ++k) {
			const lvk::TextureHandle input = k < inputs.size() ? inputs[k] : lvk::TextureHandle(test.sky);
			pass.push.inputs[k] = input.index();
			if (k < dependencies.size()) { pass.inputs[k] = dependencies[k]; }
		}
		test.post_passes.push_back(pass);
	}

	/// Builds GTAO, bloom downsample, bloom upsample, and composite passes in execution order.
	/// Unused input slots reference the sky texture, and dependencies list only newly written textures to skip redundant layout transitions.
	static void build_post_passes(SponzaTest& test) {
		NAB_ASSERT(test.post_passes.empty(), "post passes must not be built twice");

		append_post_pass(test, { .pipeline = test.gtao_pipeline, .target = test.ao, .width = test.config.width, .height = test.config.height }, { test.ambient }, { test.ambient });
		for (uint32_t i = 0; i < kBloomLevels; ++i) {
			const uint32_t source_width = i > 0 ? test.bloom_size[i - 1][0] : test.config.width;
			const uint32_t source_height = i > 0 ? test.bloom_size[i - 1][1] : test.config.height;
			const lvk::TextureHandle source = i > 0 ? lvk::TextureHandle(test.bloom_down[i - 1]) : lvk::TextureHandle(test.hdr);
			append_post_pass(test, { .pipeline = test.down_pipeline, .target = test.bloom_down[i], .width = test.bloom_size[i][0], .height = test.bloom_size[i][1], .texel_width = 1.0f / static_cast<float>(source_width), .texel_height = 1.0f / static_cast<float>(source_height) }, { source }, { source });
		}
		for (uint32_t level = kBloomLevels - 1; level > 0; --level) {
			const uint32_t i = level - 1;
			// Transition only `below` because bloom_down[i] was already transitioned for downsample.
			const lvk::TextureHandle below = i + 2 < kBloomLevels ? lvk::TextureHandle(test.bloom_up[i + 1]) : lvk::TextureHandle(test.bloom_down[i + 1]);
			append_post_pass(test, { .pipeline = test.up_pipeline, .target = test.bloom_up[i], .width = test.bloom_size[i][0], .height = test.bloom_size[i][1], .texel_width = 1.0f / static_cast<float>(test.bloom_size[i + 1][0]), .texel_height = 1.0f / static_cast<float>(test.bloom_size[i + 1][1]) }, { test.bloom_down[i], below }, { below });
		}
		// Transition only ao and bloom_up[0] because hdr and ambient were already transitioned earlier.
		append_post_pass(test, { .pipeline = test.composite_pipeline, .target = test.color, .width = test.config.width, .height = test.config.height }, { test.hdr, test.ambient, test.ao, test.bloom_up[0] }, { test.ao, test.bloom_up[0] });

		NAB_ASSERT(test.post_passes.size() == 2 * kBloomLevels + 1, "post pass count must match GTAO, bloom, and composite chain");
	}

	static void create_gpu_driven_buffers(SponzaTest& test, const scene::Scene& scene_data) {
		validate_invariants(test.context);
		NAB_ASSERT(test.gpu_driven, "GPU-driven buffer setup requires gpu_driven mode");

		const std::vector<bistro::CullDraw> cull_list = bistro::cull_draws(scene_data);
		const auto draw_count = static_cast<uint32_t>(cull_list.size());
		NAB_ASSERT(draw_count > 0, "GPU-driven scene must have at least one draw");
		std::vector<uint32_t> material_indices;
		material_indices.reserve(cull_list.size());
		for (const bistro::CullDraw& draw : cull_list) { material_indices.push_back(draw.material); }
		test.cull_draws = create_device_buffer(test.context, cull_list.size() * sizeof(bistro::CullDraw), cull_list.data());
		test.draw_materials = create_device_buffer(test.context, material_indices.size() * sizeof(uint32_t), material_indices.data());
		test.shadow_arguments = create_device_buffer(test.context, draw_count * sizeof(bistro::DrawArgs), nullptr, lvk::BufferUsageBits_Indirect);
		test.opaque_arguments = create_device_buffer(test.context, std::max(test.opaque, 1u) * sizeof(bistro::DrawArgs), nullptr, lvk::BufferUsageBits_Indirect);
		test.masked_arguments = create_device_buffer(test.context, std::max(draw_count - test.opaque, 1u) * sizeof(bistro::DrawArgs), nullptr, lvk::BufferUsageBits_Indirect);
		test.cull_groups = (draw_count + bistro::kCullGroupSize - 1) / bistro::kCullGroupSize;

		const auto gpu_address = [&](lvk::BufferHandle buffer) { return test.context.lvk_context->gpuAddress(buffer); };
		test.cull_push = {
			.frame = gpu_address(test.constants),
			.draws = gpu_address(test.cull_draws),
			.shadow_arguments = gpu_address(test.shadow_arguments),
			.opaque_arguments = gpu_address(test.opaque_arguments),
			.masked_arguments = gpu_address(test.masked_arguments),
			.draw_count = draw_count,
			.padding = 0,
		};
		test.gpu_driven_push = {
			.frame = gpu_address(test.constants),
			.materials = gpu_address(test.materials),
			.draw_materials = gpu_address(test.draw_materials),
			.shadow_map = test.shadow_color.index(),
			.material_sampler = test.material_sampler.index(),
			.shadow_sampler = test.shadow_sampler.index(),
			.sky = test.sky.index(),
		};

		NAB_ASSERT(test.cull_groups > 0, "GPU culling dispatch group count must be positive");
		NAB_ASSERT(test.shadow_arguments.valid(), "shadow indirect arguments buffer must be initialized");
	}

	static void create_gpu_driven_pipelines(SponzaTest& test) {
		validate_invariants(test.context);
		NAB_ASSERT(test.gpu_driven, "GPU-driven pipeline setup requires gpu_driven mode");

		lvk::Result result;
		test.cull_compute_shader = create_shader(test.context, bistro_csCull, sizeof(bistro_csCull), lvk::Stage_Comp);
		test.cull_pipeline = test.context.lvk_context->createComputePipeline({ .smComp = test.cull_compute_shader }, &result);
		check_result(result, "createComputePipeline");
		test.gpu_driven_vertex_shader = create_shader(test.context, bistro_vsMain, sizeof(bistro_vsMain), lvk::Stage_Vert);
		test.gpu_driven_opaque_shader = create_shader(test.context, bistro_fsOpaque, sizeof(bistro_fsOpaque), lvk::Stage_Frag);
		test.gpu_driven_masked_shader = create_shader(test.context, bistro_fsMasked, sizeof(bistro_fsMasked), lvk::Stage_Frag);
		test.gpu_driven_opaque_pipeline = create_scene_pipeline(test.context, { .vertex_shader = test.gpu_driven_vertex_shader, .fragment_shader = test.gpu_driven_opaque_shader, .vertex_layout = VertexLayout::FULL, .color_format = lvk::Format_RGBA_F16, .depth_mode = DepthMode::WRITE, .sample_count = test.config.samples, .color_count = 2 });
		test.gpu_driven_masked_pipeline = create_scene_pipeline(test.context, { .vertex_shader = test.gpu_driven_vertex_shader, .fragment_shader = test.gpu_driven_masked_shader, .vertex_layout = VertexLayout::FULL, .color_format = lvk::Format_RGBA_F16, .depth_mode = DepthMode::WRITE, .sample_count = test.config.samples, .color_count = 2 });

		NAB_ASSERT(test.cull_pipeline.valid(), "GPU culling compute pipeline must be initialized");
		NAB_ASSERT(test.gpu_driven_opaque_pipeline.valid(), "GPU-driven opaque pipeline must be initialized");
	}

	static void begin_render_pass(lvk::ICommandBuffer& command_buffer, const RenderPassTargets& targets, const lvk::Dependencies& dependencies) {
		NAB_ASSERT(targets.color.valid(), "render pass primary color target must be initialized");

		const uint32_t color_count = targets.secondary_color.valid() ? 2u : 1u;
		const lvk::LoadOp load_op = targets.color_load == ColorLoadMode::CLEAR ? lvk::LoadOp_Clear : lvk::LoadOp_DontCare;
		const lvk::StoreOp store_op = targets.resolve.valid() ? lvk::StoreOp_DontCare : lvk::StoreOp_Store;
		lvk::RenderPass render_pass;
		for (uint32_t k = 0; k < color_count; ++k) {
			render_pass.color[k] = {
				.loadOp = load_op,
				.storeOp = store_op,
				.clearColor = { .float32 = { targets.clear_color[0], targets.clear_color[1], targets.clear_color[2], targets.clear_color[3] } },
			};
		}
		render_pass.depth = { .loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_DontCare, .clearDepth = 1.0f };
		lvk::Framebuffer framebuffer;
		framebuffer.color[0].texture = targets.color;
		framebuffer.color[0].resolveTexture = targets.resolve;
		framebuffer.color[1].texture = targets.secondary_color;
		framebuffer.color[1].resolveTexture = targets.secondary_resolve;
		framebuffer.depthStencil.texture = targets.depth;
		command_buffer.cmdBeginRendering(render_pass, framebuffer, dependencies);
	}

	static void record_indirect_draws(const Context& context, lvk::ICommandBuffer& command_buffer, lvk::BufferHandle arguments_buffer, uint32_t draw_count) {
		NAB_ASSERT(arguments_buffer.valid(), "indirect arguments buffer must be initialized");
		NAB_ASSERT(context.max_draw_indirect_count >= 1, "max draw indirect count must be at least 1");

		for (uint32_t offset = 0; offset < draw_count; offset += context.max_draw_indirect_count) {
			const uint32_t chunk = std::min(context.max_draw_indirect_count, draw_count - offset);
			command_buffer.cmdDrawIndexedIndirect(arguments_buffer, static_cast<size_t>(offset) * sizeof(bistro::DrawArgs), chunk, sizeof(bistro::DrawArgs));
		}
	}

	static void record_gpu_cull_pass(const SponzaTest& test, lvk::ICommandBuffer& command_buffer) {
		NAB_ASSERT(test.gpu_driven, "record_gpu_cull_pass requires gpu_driven mode");
		NAB_ASSERT(test.cull_groups > 0, "GPU culling dispatch group count must be positive");

		// Synchronize WAR from last frame's indirect reads, then RAW into this frame's indirect reads.
		command_buffer.cmdBarrier({
			.srcStages = lvk::PipelineStageBits_DrawIndirect,
			.srcAccess = 0,
			.dstStages = lvk::PipelineStageBits_Compute,
			.dstAccess = 0,
		});
		command_buffer.cmdBindComputePipeline(test.cull_pipeline);
		command_buffer.cmdPushConstants(test.cull_push);
		command_buffer.cmdDispatch({ test.cull_groups, 1, 1 });
		command_buffer.cmdBarrier({
			.srcStages = lvk::PipelineStageBits_Compute,
			.srcAccess = lvk::AccessBits_ShaderWrite,
			.dstStages = lvk::PipelineStageBits_DrawIndirect,
			.dstAccess = lvk::AccessBits_IndirectRead,
		});
	}

	static void record_shadow_pass(const SponzaTest& test, lvk::ICommandBuffer& command_buffer, const ScenePush& push) {
		NAB_ASSERT(test.shadow_pipeline.valid(), "shadow pipeline must be initialized");
		NAB_ASSERT(!test.draws.empty(), "scene draw list must be non-empty");

		begin_render_pass(command_buffer, { .color = test.shadow_color, .depth = test.shadow_depth, .clear_color = { 1.0f, 1.0f, 1.0f, 1.0f } }, { });
		command_buffer.cmdBindRenderPipeline(test.shadow_pipeline);
		command_buffer.cmdBindDepthState({ .compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true });
		command_buffer.cmdBindVertexBuffer(0, test.vertices);
		command_buffer.cmdBindIndexBuffer(test.indices, lvk::IndexFormat_UI32);
		command_buffer.cmdPushConstants(push);
		if (test.gpu_driven) {
			record_indirect_draws(test.context, command_buffer, test.shadow_arguments, static_cast<uint32_t>(test.draws.size()));
		} else {
			for (const uint32_t draw_index : test.shadow_list) {
				const scene::Draw& draw = test.draws[draw_index];
				command_buffer.cmdDrawIndexed(draw.index_count, 1, draw.first_index, draw.vertex_offset, 0);
			}
		}
		command_buffer.cmdEndRendering();
	}

	static void record_main_pass(const SponzaTest& test, lvk::ICommandBuffer& command_buffer, ScenePush push) {
		NAB_ASSERT(test.sky_pipeline.valid(), "sky pipeline must be initialized");
		NAB_ASSERT(test.opaque <= test.draws.size(), "opaque draw count cannot exceed total draw count");

		lvk::TextureHandle shadow_handle = test.shadow_color;
		const lvk::Dependencies shadow_dependencies { .sampledImages = { &shadow_handle, 1 } };
		if (test.config.samples > 1) {
			begin_render_pass(command_buffer, { .color = test.hdr_msaa, .resolve = test.hdr, .secondary_color = test.ambient_msaa, .secondary_resolve = test.ambient, .depth = test.depth, .clear_color = { 0.0f, 0.0f, 0.0f, 1.0f } }, shadow_dependencies);
		} else {
			begin_render_pass(command_buffer, { .color = test.hdr, .secondary_color = test.ambient, .depth = test.depth, .clear_color = { 0.0f, 0.0f, 0.0f, 1.0f } }, shadow_dependencies);
		}
		const lvk::RenderPipelineHandle initial_pipeline = test.gpu_driven ? lvk::RenderPipelineHandle(test.gpu_driven_opaque_pipeline) : lvk::RenderPipelineHandle(test.opaque_pipeline);
		command_buffer.cmdBindRenderPipeline(initial_pipeline);
		command_buffer.cmdBindDepthState({ .compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true });
		if (test.gpu_driven) {
			command_buffer.cmdPushConstants(test.gpu_driven_push);
			record_indirect_draws(test.context, command_buffer, test.opaque_arguments, test.opaque);
			command_buffer.cmdBindRenderPipeline(test.gpu_driven_masked_pipeline);
			record_indirect_draws(test.context, command_buffer, test.masked_arguments, static_cast<uint32_t>(test.draws.size()) - test.opaque);
		} else {
			uint32_t bound_material = UINT32_MAX;
			bool masked = false;
			for (const uint32_t draw_index : test.main_list) {
				const scene::Draw& draw = test.draws[draw_index];
				if (!masked && draw_index >= test.opaque) {
					command_buffer.cmdBindRenderPipeline(test.masked_pipeline);
					masked = true;
				}
				if (draw.material != bound_material) {
					if (bound_material == UINT32_MAX) {
						push.material = draw.material;
						command_buffer.cmdPushConstants(push);
					} else {
						command_buffer.cmdPushConstants(draw.material, offsetof(ScenePush, material));
					}
					bound_material = draw.material;
				}
				command_buffer.cmdDrawIndexed(draw.index_count, 1, draw.first_index, draw.vertex_offset, 0);
			}
		}
		// Draw the sky fullscreen triangle behind scene geometry.
		command_buffer.cmdBindRenderPipeline(test.sky_pipeline);
		command_buffer.cmdBindDepthState({ .compareOp = lvk::CompareOp_LessEqual, .isDepthWriteEnabled = false });
		if (test.gpu_driven) { command_buffer.cmdPushConstants(test.push); }
		command_buffer.cmdDraw(3);
		command_buffer.cmdEndRendering();
	}

	static void record_post_passes(SponzaTest& test, lvk::ICommandBuffer& command_buffer) {
		NAB_ASSERT(!test.post_passes.empty(), "post pass chain must be initialized");

		for (PostPass& pass : test.post_passes) {
			begin_render_pass(command_buffer, { .color = pass.target, .clear_color = { 0.0f, 0.0f, 0.0f, 1.0f }, .color_load = ColorLoadMode::DONT_CARE }, { .sampledImages = { pass.inputs.data(), pass.input_count } });
			command_buffer.cmdBindRenderPipeline(pass.pipeline);
			command_buffer.cmdPushConstants(pass.push);
			command_buffer.cmdDraw(3);
			command_buffer.cmdEndRendering();
		}
	}

	static void validate_invariants(const SponzaTest& test) {
		lvkb::validate_invariants(test.frames);
		NAB_ASSERT(test.config.width > 0, "scene target width must be positive");
		NAB_ASSERT(test.config.height > 0, "scene target height must be positive");
		NAB_ASSERT(test.config.shadow_size > 0, "shadow map extent must be positive");
		NAB_ASSERT(test.config.samples >= 1, "MSAA sample count must be at least 1");
		NAB_ASSERT(!test.draws.empty(), "scene draw list must be non-empty");
		NAB_ASSERT(test.opaque <= test.draws.size(), "opaque draw count cannot exceed total draws");
		NAB_ASSERT(!test.gpu_driven || !test.cpu_culled, "scene cannot enable both gpu_driven and cpu_culled");
		NAB_ASSERT(test.vertices.valid(), "scene vertex buffer must be initialized");
		NAB_ASSERT(test.indices.valid(), "scene index buffer must be initialized");
		NAB_ASSERT(test.constants.valid(), "frame constants buffer must be initialized");
		NAB_ASSERT(test.materials.valid(), "materials buffer must be initialized");
		NAB_ASSERT(test.shadow_color.valid(), "shadow color target must be initialized");
		NAB_ASSERT(test.shadow_depth.valid(), "shadow depth target must be initialized");
		NAB_ASSERT(test.color.valid(), "output color target must be initialized");
		NAB_ASSERT(test.depth.valid(), "main depth target must be initialized");
		NAB_ASSERT(test.hdr.valid(), "HDR radiance target must be initialized");
		NAB_ASSERT(test.ambient.valid(), "ambient target must be initialized");
		NAB_ASSERT(test.ao.valid(), "ambient occlusion target must be initialized");
		NAB_ASSERT(test.sky.valid(), "sky texture must be initialized");
		NAB_ASSERT(test.shadow_pipeline.valid(), "shadow pipeline must be initialized");
		NAB_ASSERT(test.sky_pipeline.valid(), "sky pipeline must be initialized");
		NAB_ASSERT(test.post_passes.size() == 2 * kBloomLevels + 1, "post pass chain length must match bloom levels");
		if (test.config.samples > 1) {
			NAB_ASSERT(test.hdr_msaa.valid(), "MSAA scene requires multisampled HDR target");
			NAB_ASSERT(test.ambient_msaa.valid(), "MSAA scene requires multisampled ambient target");
		} else {
			NAB_ASSERT(test.hdr_msaa.empty(), "1x scene must not allocate multisampled HDR target");
			NAB_ASSERT(test.ambient_msaa.empty(), "1x scene must not allocate multisampled ambient target");
		}
		if (test.gpu_driven) {
			NAB_ASSERT(test.cull_pipeline.valid(), "GPU-driven scene requires culling pipeline");
			NAB_ASSERT(test.gpu_driven_opaque_pipeline.valid(), "GPU-driven scene requires opaque pipeline");
			NAB_ASSERT(test.gpu_driven_masked_pipeline.valid(), "GPU-driven scene requires masked pipeline");
			NAB_ASSERT(test.cull_groups > 0, "GPU-driven scene requires positive cull dispatch groups");
		} else {
			NAB_ASSERT(test.opaque_pipeline.valid(), "CPU-driven scene requires opaque pipeline");
			NAB_ASSERT(test.masked_pipeline.valid(), "CPU-driven scene requires masked pipeline");
		}
	}

} // namespace nab::lvkb
