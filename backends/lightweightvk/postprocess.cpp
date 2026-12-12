/// LightweightVK postprocess benchmark alternating full-screen render passes across two ping-pong targets.
///
/// Each pass reads the previous target through its bindless index in a push constant and lists it in Dependencies.
/// LightweightVK turns those Dependencies into layout transitions for sampling without hand-written image barriers.

#include "tests.h"

#include <nab/tests/postprocess.h>

#include <postprocess_fs_pattern.h>
#include <postprocess_fs_step.h>
#include <postprocess_vs.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace nab::lvkb {

	namespace {

		struct PostprocessPush {
			uint32_t texture = 0;
			uint32_t sampler = 0;
		};
		static_assert(sizeof(PostprocessPush) == 8);

		struct PostprocessTest final : Test {
			Context& context;
			postprocess::Config config;
			Frames frames;
			std::array<lvk::Holder<lvk::TextureHandle>, 2> targets;
			lvk::Holder<lvk::SamplerHandle> sampler;
			lvk::Holder<lvk::ShaderModuleHandle> vertex_shader;
			lvk::Holder<lvk::ShaderModuleHandle> pattern_fragment_shader;
			lvk::Holder<lvk::ShaderModuleHandle> step_fragment_shader;
			lvk::Holder<lvk::RenderPipelineHandle> pattern_pipeline;
			lvk::Holder<lvk::RenderPipelineHandle> step_pipeline;

			PostprocessTest(Context& owner_context, const Params& params);

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	static void validate_invariants(const PostprocessTest& test);

	std::unique_ptr<Test> create_postprocess(Context& context, const Params& params) {
		validate_invariants(context);

		std::unique_ptr<Test> created = std::make_unique<PostprocessTest>(context, params);

		NAB_ASSERT(created != nullptr, "created postprocess test must be non-null");
		return created;
	}

	PostprocessTest::PostprocessTest(Context& owner_context, const Params& params) : context(owner_context), config(postprocess::parse(params)), frames(owner_context) {
		validate_invariants(context);
		NAB_ASSERT(config.passes > 0, "postprocess pass count must be positive");

		lvk::Result result;
		for (lvk::Holder<lvk::TextureHandle>& target : targets) {
			target = context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { config.width, config.height, 1 }, .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled }, "nab target", &result);
			check_result(result, "createTexture");
		}
		sampler = context.lvk_context->createSampler({ .minFilter = lvk::SamplerFilter_Nearest, .magFilter = lvk::SamplerFilter_Nearest, .wrapU = lvk::SamplerWrap_Clamp, .wrapV = lvk::SamplerWrap_Clamp, .wrapW = lvk::SamplerWrap_Clamp }, &result);
		check_result(result, "createSampler");
		vertex_shader = create_shader(context, postprocess_vs, sizeof(postprocess_vs), lvk::Stage_Vert);
		pattern_fragment_shader = create_shader(context, postprocess_fs_pattern, sizeof(postprocess_fs_pattern), lvk::Stage_Frag);
		step_fragment_shader = create_shader(context, postprocess_fs_step, sizeof(postprocess_fs_step), lvk::Stage_Frag);
		lvk::RenderPipelineDesc pipeline_descriptor { .smVert = vertex_shader, .smFrag = pattern_fragment_shader };
		pipeline_descriptor.color[0].format = lvk::Format_RGBA_UN8;
		pattern_pipeline = context.lvk_context->createRenderPipeline(pipeline_descriptor, &result);
		check_result(result, "createRenderPipeline");
		pipeline_descriptor.smFrag = step_fragment_shader;
		step_pipeline = context.lvk_context->createRenderPipeline(pipeline_descriptor, &result);
		check_result(result, "createRenderPipeline");

		validate_invariants(*this);
	}

	FrameResult PostprocessTest::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> sample = acquire_frame(frames, index)) { result.gpu.push_back(*sample); }
		const auto start_time = std::chrono::steady_clock::now();

		lvk::ICommandBuffer& command_buffer = begin_frame(frames);
		lvk::RenderPass render_pass;
		render_pass.color[0] = { .loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store };
		for (uint32_t pass_index = 0; pass_index < config.passes; ++pass_index) {
			const uint32_t destination_index = pass_index % 2;
			const uint32_t source_index = 1 - destination_index;
			lvk::Framebuffer framebuffer;
			framebuffer.color[0].texture = targets[destination_index];
			lvk::TextureHandle source_texture = targets[source_index];
			lvk::Dependencies dependencies;
			if (pass_index > 0) { dependencies.sampledImages = { &source_texture, 1 }; }
			command_buffer.cmdBeginRendering(render_pass, framebuffer, dependencies);
			if (pass_index == 0) {
				command_buffer.cmdBindRenderPipeline(pattern_pipeline);
			} else if (pass_index == 1) {
				command_buffer.cmdBindRenderPipeline(step_pipeline);
				const PostprocessPush push { .texture = source_texture.index(), .sampler = sampler.index() };
				command_buffer.cmdPushConstants(push);
			} else {
				const uint32_t texture_index = source_texture.index();
				command_buffer.cmdPushConstants(texture_index, offsetof(PostprocessPush, texture));
			}
			command_buffer.cmdDraw(3);
			command_buffer.cmdEndRendering();
		}
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		validate_invariants(*this);
		return result;
	}

	std::vector<GpuSample> PostprocessTest::drain() {
		validate_invariants(*this);

		std::vector<GpuSample> samples = drain_frames(frames);

		validate_invariants(*this);
		return samples;
	}

	nab::Image PostprocessTest::readback() {
		validate_invariants(*this);

		const uint32_t final_index = postprocess::final_target(config);
		NAB_ASSERT(final_index < targets.size(), "final postprocess target index out of range");
		nab::Image image = read_texture(context, targets[final_index], config.width, config.height);

		NAB_ASSERT(image.width == config.width, "readback image width must match target width");
		NAB_ASSERT(image.height == config.height, "readback image height must match target height");
		return image;
	}

	// --- helpers ---

	static void validate_invariants(const PostprocessTest& test) {
		lvkb::validate_invariants(test.frames);
		NAB_ASSERT(test.config.passes > 0, "postprocess pass count must be positive");
		NAB_ASSERT(test.config.width > 0, "postprocess target width must be positive");
		NAB_ASSERT(test.config.height > 0, "postprocess target height must be positive");
		NAB_ASSERT(test.targets[0].valid(), "first ping-pong target must be initialized");
		NAB_ASSERT(test.targets[1].valid(), "second ping-pong target must be initialized");
		NAB_ASSERT(test.sampler.valid(), "postprocess sampler must be initialized");
		NAB_ASSERT(test.pattern_pipeline.valid(), "pattern render pipeline must be initialized");
		NAB_ASSERT(test.step_pipeline.valid(), "step render pipeline must be initialized");
	}

} // namespace nab::lvkb
