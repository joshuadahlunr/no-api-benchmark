/// LightweightVK pipeline_create benchmark measuring createShaderModule, create*Pipeline, first bind, and destroy per frame.
///
/// LightweightVK builds pipelines lazily on first bind, so each frame binds the pipeline in a submitted command buffer.
/// Retirement paces across two in-flight submits outside the timer so deferred destructions reclaim deterministically.

#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/pipeline_create.h>

#include <pipeline_create_cs.h>
#include <pipeline_create_fs.h>
#include <pipeline_create_vs.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace nab::lvkb {

	namespace {

		enum class GraphicsPassMode {
			DISCARD,
			CLEAR_AND_STORE,
		};

		struct PipelineSlot {
			lvk::SubmitHandle submit_handle;
			bool pending = false;
		};

		struct BuiltPipeline {
			lvk::Holder<lvk::ShaderModuleHandle> first_shader;
			lvk::Holder<lvk::ShaderModuleHandle> second_shader;
			lvk::Holder<lvk::ComputePipelineHandle> compute;
			lvk::Holder<lvk::RenderPipelineHandle> graphics;
		};

		struct PipelineCreateTest final : Test {
			Context& context;
			pipeline_create::Config config;
			lvk::Holder<lvk::TextureHandle> target;
			std::array<PipelineSlot, Frames::kInFlight> slots { };

			PipelineCreateTest(Context& owner_context, const Params& params);
			~PipelineCreateTest() override;

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static BuiltPipeline create_salted_pipeline(PipelineCreateTest& test, uint32_t salt);
	static void bind_graphics_pass(const PipelineCreateTest& test, lvk::ICommandBuffer& command_buffer, const BuiltPipeline& built_pipeline, GraphicsPassMode pass_mode);
	static void wait_and_clear_slots(PipelineCreateTest& test);
	static void validate_invariants(const PipelineCreateTest& test);

	std::unique_ptr<Test> create_pipeline_create(Context& context, const Params& params) {
		validate_invariants(context);

		std::unique_ptr<Test> created = std::make_unique<PipelineCreateTest>(context, params);

		NAB_ASSERT(created != nullptr, "created pipeline_create test must be non-null");
		return created;
	}

	PipelineCreateTest::PipelineCreateTest(Context& owner_context, const Params& params) : context(owner_context), config(pipeline_create::parse(params)) {
		validate_invariants(context);

		if (config.graphics) {
			lvk::Result result;
			target = context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge, 1 }, .usage = lvk::TextureUsageBits_Attachment }, nullptr, &result);
			check_result(result, "createTexture");
		}

		validate_invariants(*this);
	}

	PipelineCreateTest::~PipelineCreateTest() {
		NAB_ASSERT(context.lvk_context != nullptr, "owner context must outlive PipelineCreateTest");

		wait_and_clear_slots(*this);
	}

	FrameResult PipelineCreateTest::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		PipelineSlot& slot = slots[index % Frames::kInFlight];
		if (slot.pending) {
			context.lvk_context->wait(slot.submit_handle);
			slot.pending = false;
		}
		const uint32_t salt = pipeline_create::salt(config, index);
		NAB_ASSERT(config.cold ? salt > 0 : salt == 0, "pipeline_create salt must match cache mode");
		const auto start_time = std::chrono::steady_clock::now();
		{
			const BuiltPipeline built_pipeline = create_salted_pipeline(*this, salt);
			lvk::ICommandBuffer& command_buffer = context.lvk_context->acquireCommandBuffer();
			if (config.graphics) {
				bind_graphics_pass(*this, command_buffer, built_pipeline, GraphicsPassMode::DISCARD);
				command_buffer.cmdEndRendering();
			} else {
				command_buffer.cmdBindComputePipeline(built_pipeline.compute);
			}
			slot.submit_handle = context.lvk_context->submit(command_buffer);
			slot.pending = true;
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		NAB_ASSERT(slot.pending, "submitted pipeline_create slot must be marked pending");
		return result;
	}

	std::vector<GpuSample> PipelineCreateTest::drain() {
		validate_invariants(*this);

		wait_and_clear_slots(*this);

		validate_invariants(*this);
		return { };
	}

	nab::Image PipelineCreateTest::readback() {
		validate_invariants(*this);

		const BuiltPipeline built_pipeline = create_salted_pipeline(*this, 0);
		if (config.graphics) {
			lvk::ICommandBuffer& command_buffer = context.lvk_context->acquireCommandBuffer();
			bind_graphics_pass(*this, command_buffer, built_pipeline, GraphicsPassMode::CLEAR_AND_STORE);
			command_buffer.cmdDraw(3);
			command_buffer.cmdEndRendering();
			context.lvk_context->wait(context.lvk_context->submit(command_buffer));
			nab::Image image = read_texture(context, target, pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge);

			NAB_ASSERT(image.width == pipeline_create::kGraphicsEdge, "graphics readback width must match kGraphicsEdge");
			NAB_ASSERT(image.height == pipeline_create::kGraphicsEdge, "graphics readback height must match kGraphicsEdge");
			return image;
		}
		const lvk::Holder<lvk::BufferHandle> buffer = create_device_buffer(context, pipeline_create::kComputeWords * 4);
		const uint64_t address = context.lvk_context->gpuAddress(buffer);
		NAB_ASSERT(address != 0, "compute verification buffer device address must be non-zero");
		lvk::ICommandBuffer& command_buffer = context.lvk_context->acquireCommandBuffer();
		command_buffer.cmdBindComputePipeline(built_pipeline.compute);
		command_buffer.cmdPushConstants(address);
		command_buffer.cmdDispatch({ 1, 1, 1 });
		context.lvk_context->wait(context.lvk_context->submit(command_buffer));
		const std::vector<uint8_t> bytes = read_buffer(context, buffer, pipeline_create::kComputeWords * 4);
		nab::Image image = words_image(bytes.data(), bytes.size());

		NAB_ASSERT(bytes.size() == pipeline_create::kComputeWords * 4, "compute readback byte count must match kComputeWords");
		NAB_ASSERT(!image.rgba.empty(), "compute pipeline_create readback must be non-empty");
		return image;
	}

	// --- helpers ---

	static BuiltPipeline create_salted_pipeline(PipelineCreateTest& test, uint32_t salt) {
		validate_invariants(test);

		lvk::SpecializationConstantDesc specialization;
		specialization.entries[0] = { .constantId = 0, .offset = 0, .size = sizeof(uint32_t) };
		specialization.data = &salt;
		specialization.dataSize = sizeof(salt);
		BuiltPipeline built_pipeline;
		lvk::Result result;
		if (test.config.graphics) {
			built_pipeline.first_shader = create_shader(test.context, pipeline_create_vs, sizeof(pipeline_create_vs), lvk::Stage_Vert);
			built_pipeline.second_shader = create_shader(test.context, pipeline_create_fs, sizeof(pipeline_create_fs), lvk::Stage_Frag);
			lvk::RenderPipelineDesc pipeline_descriptor {
				.smVert = built_pipeline.first_shader,
				.smFrag = built_pipeline.second_shader,
				.specInfo = specialization,
			};
			pipeline_descriptor.color[0].format = lvk::Format_RGBA_UN8;
			built_pipeline.graphics = test.context.lvk_context->createRenderPipeline(pipeline_descriptor, &result);
			check_result(result, "createRenderPipeline");

			NAB_ASSERT(built_pipeline.first_shader.valid(), "vertex shader module must be initialized");
			NAB_ASSERT(built_pipeline.second_shader.valid(), "fragment shader module must be initialized");
			NAB_ASSERT(built_pipeline.graphics.valid(), "created graphics pipeline must be initialized");
		} else {
			built_pipeline.first_shader = create_shader(test.context, pipeline_create_cs, sizeof(pipeline_create_cs), lvk::Stage_Comp);
			built_pipeline.compute = test.context.lvk_context->createComputePipeline({ .smComp = built_pipeline.first_shader, .specInfo = specialization }, &result);
			check_result(result, "createComputePipeline");

			NAB_ASSERT(built_pipeline.first_shader.valid(), "compute shader module must be initialized");
			NAB_ASSERT(built_pipeline.compute.valid(), "created compute pipeline must be initialized");
		}
		return built_pipeline;
	}

	// Binding inside a render pass forces lvk to build the graphics pipeline and leaves the pass open.
	static void bind_graphics_pass(const PipelineCreateTest& test, lvk::ICommandBuffer& command_buffer, const BuiltPipeline& built_pipeline, GraphicsPassMode pass_mode) {
		validate_invariants(test);
		NAB_ASSERT(test.config.graphics, "bind_graphics_pass requires graphics pipeline_create mode");
		NAB_ASSERT(built_pipeline.graphics.valid(), "graphics pipeline handle must be initialized");

		const bool clear_and_store = pass_mode == GraphicsPassMode::CLEAR_AND_STORE;
		lvk::RenderPass render_pass;
		render_pass.color[0] = {
			.loadOp = clear_and_store ? lvk::LoadOp_Clear : lvk::LoadOp_DontCare,
			.storeOp = clear_and_store ? lvk::StoreOp_Store : lvk::StoreOp_DontCare,
		};
		lvk::Framebuffer framebuffer;
		framebuffer.color[0].texture = test.target;
		command_buffer.cmdBeginRendering(render_pass, framebuffer);
		command_buffer.cmdBindRenderPipeline(built_pipeline.graphics);
	}

	static void wait_and_clear_slots(PipelineCreateTest& test) {
		validate_invariants(test);

		test.context.lvk_context->wait({ });
		for (PipelineSlot& slot : test.slots) { slot.pending = false; }

		for (const PipelineSlot& slot : test.slots) { NAB_ASSERT(!slot.pending, "pipeline_create slot must be idle after waiting"); }
	}

	static void validate_invariants(const PipelineCreateTest& test) {
		lvkb::validate_invariants(test.context);
		if (test.config.graphics) {
			NAB_ASSERT(test.target.valid(), "graphics pipeline_create requires an initialized render target");
		} else {
			NAB_ASSERT(test.target.empty(), "compute pipeline_create must not allocate a render target");
		}
	}

} // namespace nab::lvkb
