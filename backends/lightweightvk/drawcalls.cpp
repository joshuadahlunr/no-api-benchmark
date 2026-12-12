/// LightweightVK drawcalls benchmark using device-addressed object buffers and lvk's command buffer ring.
///
/// The `native` and `push` variants push the object address and index per draw because lvk has no buffer descriptors.
/// The `baseinstance` variant pushes the object address once and passes the object index via firstInstance.
/// The `indirect` variant pushes the object address once and submits chunked cmdDrawIndexedIndirect calls.

#include "tests.h"

#include <nab/tests/drawcalls.h>

#include <drawcalls_fs.h>
#include <drawcalls_vs_instance.h>
#include <drawcalls_vs_push.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace nab::lvkb {

	namespace {

		struct DrawcallsPush {
			uint64_t objects = 0;
			uint32_t object = 0;
			uint32_t padding = 0;
		};
		static_assert(sizeof(DrawcallsPush) == 16);

		enum class DrawcallsVariant {
			PUSH,
			BASE_INSTANCE,
			INDIRECT,
		};

		struct DrawcallsTest final : Test {
			Context& context;
			drawcalls::Config config;
			Frames frames;
			lvk::Holder<lvk::BufferHandle> vertices;
			lvk::Holder<lvk::BufferHandle> indices;
			lvk::Holder<lvk::BufferHandle> objects;
			lvk::Holder<lvk::BufferHandle> indirect;
			uint64_t objects_address = 0;
			lvk::Holder<lvk::TextureHandle> target;
			lvk::Holder<lvk::ShaderModuleHandle> vertex_shader;
			lvk::Holder<lvk::ShaderModuleHandle> fragment_shader;
			lvk::Holder<lvk::RenderPipelineHandle> pipeline;
			DrawcallsVariant variant = DrawcallsVariant::PUSH;

			DrawcallsTest(Context& owner_context, const Params& params);

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static DrawcallsVariant parse_drawcalls_variant(const std::string& variant_name);
	static void record_draws(const DrawcallsTest& test, lvk::ICommandBuffer& command_buffer);
	static void validate_invariants(const DrawcallsTest& test);

	std::unique_ptr<Test> create_drawcalls(Context& context, const Params& params) {
		validate_invariants(context);

		std::unique_ptr<Test> created = std::make_unique<DrawcallsTest>(context, params);

		NAB_ASSERT(created != nullptr, "created drawcalls test must be non-null");
		return created;
	}

	lvk::VertexInput grid_vertex_input() {
		lvk::VertexInput input;
		input.attributes[0] = { .location = 0, .binding = 0, .format = lvk::VertexFormat_Float2, .offset = 0 };
		input.inputBindings[0] = { .stride = 2 * sizeof(float) };

		NAB_ASSERT(input.inputBindings[0].stride == 8, "grid vertex stride must be 8 bytes");
		NAB_ASSERT(input.attributes[0].format == lvk::VertexFormat_Float2, "grid vertex attribute 0 must be Float2");
		return input;
	}

	DrawcallsTest::DrawcallsTest(Context& owner_context, const Params& params) : context(owner_context), config(drawcalls::parse(params)), frames(owner_context) {
		validate_invariants(context);

		variant = parse_drawcalls_variant(config.variant);
		const std::vector<float> vertex_data = drawcalls::make_vertices(config);
		const std::vector<uint32_t> index_data = drawcalls::make_indices();
		const std::vector<drawcalls::Object> object_data = drawcalls::make_objects(config);
		vertices = create_device_buffer(context, vertex_data.size() * sizeof(float), vertex_data.data(), lvk::BufferUsageBits_Vertex);
		indices = create_device_buffer(context, index_data.size() * sizeof(uint32_t), index_data.data(), lvk::BufferUsageBits_Index);
		objects = create_device_buffer(context, object_data.size() * sizeof(drawcalls::Object), object_data.data());
		if (variant == DrawcallsVariant::INDIRECT) {
			const std::vector<drawcalls::DrawIndexedIndirect> indirect_data = drawcalls::make_indirect(config);
			indirect = create_device_buffer(context, indirect_data.size() * sizeof(drawcalls::DrawIndexedIndirect), indirect_data.data(), lvk::BufferUsageBits_Indirect);
		}
		objects_address = context.lvk_context->gpuAddress(objects);

		lvk::Result result;
		target = context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { config.width, config.height, 1 }, .usage = lvk::TextureUsageBits_Attachment }, "nab target", &result);
		check_result(result, "createTexture");

		if (variant == DrawcallsVariant::PUSH) {
			vertex_shader = create_shader(context, drawcalls_vs_push, sizeof(drawcalls_vs_push), lvk::Stage_Vert);
		} else {
			vertex_shader = create_shader(context, drawcalls_vs_instance, sizeof(drawcalls_vs_instance), lvk::Stage_Vert);
		}
		fragment_shader = create_shader(context, drawcalls_fs, sizeof(drawcalls_fs), lvk::Stage_Frag);
		lvk::RenderPipelineDesc pipeline_descriptor { .vertexInput = grid_vertex_input(), .smVert = vertex_shader, .smFrag = fragment_shader };
		pipeline_descriptor.color[0].format = lvk::Format_RGBA_UN8;
		pipeline = context.lvk_context->createRenderPipeline(pipeline_descriptor, &result);
		check_result(result, "createRenderPipeline");

		validate_invariants(*this);
	}

	FrameResult DrawcallsTest::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> sample = acquire_frame(frames, index)) { result.gpu.push_back(*sample); }
		const auto start_time = std::chrono::steady_clock::now();

		lvk::ICommandBuffer& command_buffer = begin_frame(frames);
		lvk::RenderPass render_pass;
		render_pass.color[0] = {
			.loadOp = lvk::LoadOp_Clear,
			.storeOp = lvk::StoreOp_Store,
			.clearColor = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } }, // drawcalls::kClearColor
		};
		lvk::Framebuffer framebuffer;
		framebuffer.color[0].texture = target;
		command_buffer.cmdBeginRendering(render_pass, framebuffer);
		command_buffer.cmdBindRenderPipeline(pipeline);
		command_buffer.cmdBindVertexBuffer(0, vertices);
		command_buffer.cmdBindIndexBuffer(indices, lvk::IndexFormat_UI32);
		const DrawcallsPush push { .objects = objects_address };
		command_buffer.cmdPushConstants(push);
		record_draws(*this, command_buffer);
		command_buffer.cmdEndRendering();
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		validate_invariants(*this);
		return result;
	}

	std::vector<GpuSample> DrawcallsTest::drain() {
		validate_invariants(*this);

		std::vector<GpuSample> samples = drain_frames(frames);

		validate_invariants(*this);
		return samples;
	}

	nab::Image DrawcallsTest::readback() {
		validate_invariants(*this);

		nab::Image image = read_texture(context, target, config.width, config.height);

		NAB_ASSERT(image.width == config.width, "readback image width must match target width");
		NAB_ASSERT(image.height == config.height, "readback image height must match target height");
		return image;
	}

	// --- helpers ---

	static DrawcallsVariant parse_drawcalls_variant(const std::string& variant_name) {
		NAB_ASSERT(!variant_name.empty(), "drawcalls variant name must be non-empty");

		if (variant_name == "push" || variant_name == "native") { return DrawcallsVariant::PUSH; }
		if (variant_name == "baseinstance") { return DrawcallsVariant::BASE_INSTANCE; }

		NAB_ASSERT(variant_name == "indirect", "unexpected drawcalls variant name");
		return DrawcallsVariant::INDIRECT;
	}

	static void record_draws(const DrawcallsTest& test, lvk::ICommandBuffer& command_buffer) {
		const uint32_t draw_count = test.config.draws;
		NAB_ASSERT(draw_count > 0, "drawcalls draw count must be positive");
		NAB_ASSERT(test.context.max_draw_indirect_count >= 1, "max draw indirect count must be at least 1");

		// clang-format off
		switch (test.variant) {
		break; case DrawcallsVariant::PUSH:
			for (uint32_t i = 0; i < draw_count; ++i) {
				if (i > 0) { command_buffer.cmdPushConstants(i, offsetof(DrawcallsPush, object)); }
				command_buffer.cmdDrawIndexed(drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), 0);
			}
		break; case DrawcallsVariant::BASE_INSTANCE:
			for (uint32_t i = 0; i < draw_count; ++i) { command_buffer.cmdDrawIndexed(drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), i); }
		break; case DrawcallsVariant::INDIRECT:
			for (uint32_t offset = 0; offset < draw_count; offset += test.context.max_draw_indirect_count) {
				const uint32_t chunk = std::min(test.context.max_draw_indirect_count, draw_count - offset);
				command_buffer.cmdDrawIndexedIndirect(test.indirect, static_cast<size_t>(offset) * sizeof(drawcalls::DrawIndexedIndirect), chunk, sizeof(drawcalls::DrawIndexedIndirect));
			}
		}
		// clang-format on
	}

	static void validate_invariants(const DrawcallsTest& test) {
		lvkb::validate_invariants(test.frames);
		NAB_ASSERT(test.config.draws > 0, "drawcalls draw count must be positive");
		NAB_ASSERT(test.config.width > 0, "drawcalls target width must be positive");
		NAB_ASSERT(test.config.height > 0, "drawcalls target height must be positive");
		NAB_ASSERT(test.vertices.valid(), "drawcalls vertex buffer must be initialized");
		NAB_ASSERT(test.indices.valid(), "drawcalls index buffer must be initialized");
		NAB_ASSERT(test.objects.valid(), "drawcalls object buffer must be initialized");
		NAB_ASSERT(test.objects_address != 0, "drawcalls object buffer address must be non-zero");
		NAB_ASSERT(test.target.valid(), "drawcalls color target must be initialized");
		NAB_ASSERT(test.pipeline.valid(), "drawcalls render pipeline must be initialized");
		if (test.variant == DrawcallsVariant::INDIRECT) {
			NAB_ASSERT(test.indirect.valid(), "indirect drawcalls variant requires an indirect buffer");
		} else {
			NAB_ASSERT(test.indirect.empty(), "non-indirect drawcalls variant must not allocate an indirect buffer");
		}
	}

} // namespace nab::lvkb
