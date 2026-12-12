/// LightweightVK binding_changes benchmark cycling pipelines and bindless textures across draws.
///
/// Textures travel as bindless indices in the per-draw push constant so switching textures performs no descriptor bind.
/// Pipelines specialize one shader per index and switch via cmdBindRenderPipeline when a draw changes pipeline.

#include "tests.h"

#include <nab/tests/binding_changes.h>

#include <binding_changes_fs.h>
#include <binding_changes_vs.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace nab::lvkb {

	namespace {

		struct BindingChangesPush {
			uint64_t objects = 0;
			uint32_t object = 0;
			uint32_t texture = 0;
			uint32_t sampler = 0;
			uint32_t padding = 0;
		};
		static_assert(sizeof(BindingChangesPush) == 24);

		struct BindingChangesTest final : Test {
			Context& context;
			binding_changes::Config config;
			Frames frames;
			lvk::Holder<lvk::BufferHandle> vertices;
			lvk::Holder<lvk::BufferHandle> indices;
			lvk::Holder<lvk::BufferHandle> objects;
			uint64_t objects_address = 0;
			std::vector<lvk::Holder<lvk::TextureHandle>> textures;
			lvk::Holder<lvk::SamplerHandle> sampler;
			lvk::Holder<lvk::TextureHandle> target;
			lvk::Holder<lvk::ShaderModuleHandle> vertex_shader;
			lvk::Holder<lvk::ShaderModuleHandle> fragment_shader;
			std::vector<lvk::Holder<lvk::RenderPipelineHandle>> pipelines;

			BindingChangesTest(Context& owner_context, const Params& params);

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	static void create_textures_and_target(BindingChangesTest& test);
	static void create_pipelines(BindingChangesTest& test);
	static void validate_invariants(const BindingChangesTest& test);

	std::unique_ptr<Test> create_binding_changes(Context& context, const Params& params) {
		validate_invariants(context);

		std::unique_ptr<Test> created = std::make_unique<BindingChangesTest>(context, params);

		NAB_ASSERT(created != nullptr, "created binding_changes test must be non-null");
		return created;
	}

	BindingChangesTest::BindingChangesTest(Context& owner_context, const Params& params) : context(owner_context), config(binding_changes::parse(params)), frames(owner_context) {
		validate_invariants(context);
		NAB_ASSERT(config.distinct > 0, "distinct resource count must be positive");

		const drawcalls::Config& grid = config.grid;
		const std::vector<float> vertex_data = drawcalls::make_vertices(grid);
		const std::vector<uint32_t> index_data = drawcalls::make_indices();
		const std::vector<drawcalls::Object> object_data = drawcalls::make_objects(grid);
		vertices = create_device_buffer(context, vertex_data.size() * sizeof(float), vertex_data.data(), lvk::BufferUsageBits_Vertex);
		indices = create_device_buffer(context, index_data.size() * sizeof(uint32_t), index_data.data(), lvk::BufferUsageBits_Index);
		objects = create_device_buffer(context, object_data.size() * sizeof(drawcalls::Object), object_data.data());
		objects_address = context.lvk_context->gpuAddress(objects);

		create_textures_and_target(*this);
		create_pipelines(*this);

		validate_invariants(*this);
	}

	FrameResult BindingChangesTest::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> sample = acquire_frame(frames, index)) { result.gpu.push_back(*sample); }
		const auto start_time = std::chrono::steady_clock::now();

		lvk::ICommandBuffer& command_buffer = begin_frame(frames);
		lvk::RenderPass render_pass;
		render_pass.color[0] = {
			.loadOp = lvk::LoadOp_Clear,
			.storeOp = lvk::StoreOp_Store,
			.clearColor = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } },
		};
		lvk::Framebuffer framebuffer;
		framebuffer.color[0].texture = target;
		command_buffer.cmdBeginRendering(render_pass, framebuffer);
		command_buffer.cmdBindVertexBuffer(0, vertices);
		command_buffer.cmdBindIndexBuffer(indices, lvk::IndexFormat_UI32);
		BindingChangesPush push { .objects = objects_address, .sampler = sampler.index() };
		uint32_t bound_pipeline = UINT32_MAX;
		for (uint32_t i = 0; i < config.grid.draws; ++i) {
			const uint32_t pipeline_index = binding_changes::pipeline_of(config, i);
			if (pipeline_index != bound_pipeline) {
				command_buffer.cmdBindRenderPipeline(pipelines[pipeline_index]);
				bound_pipeline = pipeline_index;
			}
			if (i == 0) {
				push.object = 0;
				push.texture = textures[binding_changes::texture_of(config, 0)].index();
				command_buffer.cmdPushConstants(push);
			} else {
				const uint32_t per_draw[2] = { i, textures[binding_changes::texture_of(config, i)].index() };
				command_buffer.cmdPushConstants(per_draw, offsetof(BindingChangesPush, object));
			}
			command_buffer.cmdDrawIndexed(drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), 0);
		}
		command_buffer.cmdEndRendering();
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		validate_invariants(*this);
		return result;
	}

	std::vector<GpuSample> BindingChangesTest::drain() {
		validate_invariants(*this);

		std::vector<GpuSample> samples = drain_frames(frames);

		validate_invariants(*this);
		return samples;
	}

	nab::Image BindingChangesTest::readback() {
		validate_invariants(*this);

		nab::Image image = read_texture(context, target, config.grid.width, config.grid.height);

		NAB_ASSERT(image.width == config.grid.width, "readback image width must match target width");
		NAB_ASSERT(image.height == config.grid.height, "readback image height must match target height");
		return image;
	}

	// --- helpers ---

	static void create_textures_and_target(BindingChangesTest& test) {
		validate_invariants(test.context);
		NAB_ASSERT(test.config.distinct > 0, "distinct texture count must be positive");
		NAB_ASSERT(test.textures.empty(), "textures must not be initialized twice");

		lvk::Result result;
		test.textures.reserve(test.config.distinct);
		for (uint32_t texture_index = 0; texture_index < test.config.distinct; ++texture_index) {
			const std::vector<uint32_t> texels = binding_changes::make_texture(texture_index);
			test.textures.push_back(test.context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { binding_changes::kTextureSize, binding_changes::kTextureSize, 1 }, .usage = lvk::TextureUsageBits_Sampled, .data = texels.data() }, "nab texture", &result));
			check_result(result, "createTexture");
		}
		test.sampler = test.context.lvk_context->createSampler({ .minFilter = lvk::SamplerFilter_Nearest, .magFilter = lvk::SamplerFilter_Nearest, .wrapU = lvk::SamplerWrap_Clamp, .wrapV = lvk::SamplerWrap_Clamp, .wrapW = lvk::SamplerWrap_Clamp }, &result);
		check_result(result, "createSampler");
		test.target = test.context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { test.config.grid.width, test.config.grid.height, 1 }, .usage = lvk::TextureUsageBits_Attachment }, "nab target", &result);
		check_result(result, "createTexture");

		NAB_ASSERT(test.textures.size() == test.config.distinct, "created texture count must match distinct count");
		NAB_ASSERT(test.sampler.valid(), "created nearest sampler must be initialized");
		NAB_ASSERT(test.target.valid(), "created color target must be initialized");
	}

	static void create_pipelines(BindingChangesTest& test) {
		validate_invariants(test.context);
		NAB_ASSERT(test.config.distinct > 0, "distinct pipeline count must be positive");
		NAB_ASSERT(test.pipelines.empty(), "pipelines must not be initialized twice");

		test.vertex_shader = create_shader(test.context, binding_changes_vs, sizeof(binding_changes_vs), lvk::Stage_Vert);
		test.fragment_shader = create_shader(test.context, binding_changes_fs, sizeof(binding_changes_fs), lvk::Stage_Frag);
		lvk::Result result;
		test.pipelines.reserve(test.config.distinct);
		for (uint32_t pipeline_index = 0; pipeline_index < test.config.distinct; ++pipeline_index) {
			lvk::RenderPipelineDesc pipeline_descriptor {
				.vertexInput = grid_vertex_input(),
				.smVert = test.vertex_shader,
				.smFrag = test.fragment_shader,
			};
			pipeline_descriptor.specInfo.entries[0] = { .constantId = 0, .offset = 0, .size = sizeof(uint32_t) };
			pipeline_descriptor.specInfo.data = &pipeline_index;
			pipeline_descriptor.specInfo.dataSize = sizeof(uint32_t);
			pipeline_descriptor.color[0].format = lvk::Format_RGBA_UN8;
			test.pipelines.push_back(test.context.lvk_context->createRenderPipeline(pipeline_descriptor, &result));
			check_result(result, "createRenderPipeline");
		}

		NAB_ASSERT(test.pipelines.size() == test.config.distinct, "created pipeline count must match distinct count");
	}

	static void validate_invariants(const BindingChangesTest& test) {
		lvkb::validate_invariants(test.frames);
		NAB_ASSERT(test.config.distinct > 0, "binding_changes distinct count must be positive");
		NAB_ASSERT(test.config.grid.draws > 0, "binding_changes draw count must be positive");
		NAB_ASSERT(test.vertices.valid(), "binding_changes vertex buffer must be initialized");
		NAB_ASSERT(test.indices.valid(), "binding_changes index buffer must be initialized");
		NAB_ASSERT(test.objects.valid(), "binding_changes object buffer must be initialized");
		NAB_ASSERT(test.objects_address != 0, "binding_changes object buffer address must be non-zero");
		NAB_ASSERT(test.textures.size() == test.config.distinct, "texture count must match distinct count");
		NAB_ASSERT(test.pipelines.size() == test.config.distinct, "pipeline count must match distinct count");
		NAB_ASSERT(test.sampler.valid(), "binding_changes sampler must be initialized");
		NAB_ASSERT(test.target.valid(), "binding_changes color target must be initialized");
	}

} // namespace nab::lvkb
