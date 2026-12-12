/// Resource and pipeline benchmarks for no-api (create_destroy, transfer, and pipeline_create), shared by no-api/Vulkan and no-api/WebGPU.
///
/// create_destroy allocates and frees MEMORY_GPU buffers or MEMORY_TEXTURE textures with heap descriptors on the CPU each frame.
/// transfer copies between a persistent MEMORY_DEFAULT or MEMORY_READBACK staging allocation and MEMORY_GPU, waiting on the submission semaphore.
/// pipeline_create compiles runtime Slang source with a per-frame salt for cold runs or salt 0 for warm cache hits, then frees the pipeline.

#include "common.h"

#include <nab/tests/common.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/pipeline_create.h>
#include <nab/tests/transfer.h>

#include <nab_common_src.h>
#include <postprocess_common_src.h>
#include <salted_common_src.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::noapi {

	static constexpr size_t kBufferAlignmentBytes = 16;
	static constexpr size_t kTransferStagingAlignmentBytes = 256;

	static constexpr const char* kSaltedCompute = R"slang(
import noapi;
import salted_common;
static const uint kSalt = {}u;
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 t : SV_GroupThreadID) {{ gpuComputeData<uint>()[int(t.x)] = saltedComputeValue(t.x, kSalt); }}
)slang";

	static constexpr const char* kFullscreenVertex = R"slang(
import noapi;
import postprocess_common;
[shader("vertex")]
FullscreenVaryings vertexMain(uint vertex : SV_VertexID) { return fullscreenVertex(vertex); }
)slang";

	static constexpr const char* kSaltedFragment = R"slang(
import noapi;
import salted_common;
import postprocess_common;
static const uint kSalt = {}u;
[shader("fragment")]
float4 fragmentMain(FullscreenVaryings v) : SV_Target {{ return saltedColor(v.position, kSalt); }}
)slang";

	namespace {

		struct CreateDestroy final : Test {
			Context& context;
			GpuQueue* queue = nullptr;
			create_destroy::Config config;
			std::vector<gpu*> buffers;
			std::vector<Texture> textures;
			GpuTextureDescriptor* heap = nullptr;
			GpuTextureDesc descriptor { };
			GpuTextureSizeAlign descriptor_size { };

			CreateDestroy(Context& owner_context, const Params& params);
			~CreateDestroy() override;

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			Image readback() override;
		};

		struct Transfer final : Test {
			Context& context;
			GpuQueue* queue = nullptr;
			transfer::Config config;
			std::vector<uint32_t> host;
			gpu* device = nullptr;
			void* staging = nullptr;
			gpu* staging_gpu = nullptr;

			Transfer(Context& owner_context, const Params& params);
			~Transfer() override;

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			Image readback() override;
		};

		struct PipelineCreate final : Test {
			Context& context;
			GpuQueue* queue = nullptr;
			pipeline_create::Config config;
			Texture dummy_target { };
			gpu* dummy_indices = nullptr;

			PipelineCreate(Context& owner_context, const Params& params);
			~PipelineCreate() override;

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			Image readback() override;
		};

	} // namespace

	static void churn_textures(CreateDestroy& state);
	static void churn_buffers(CreateDestroy& state);
	static void validate_invariants(const CreateDestroy& state);

	static void release_transfer_resources(Transfer& state);
	static void validate_invariants(const Transfer& state);

	[[nodiscard]] static std::string salted_shader_source(const pipeline_create::Config& config, uint32_t salt);
	[[nodiscard]] static GpuPipeline* create_salted_pipeline(const PipelineCreate& state, const std::string& source);
	static void release_pipeline_create_resources(PipelineCreate& state);
	static void validate_invariants(const PipelineCreate& state);

	std::unique_ptr<Test> create_create_destroy(Context& context, const Params& params) {
		validate_invariants(context);

		auto instance = std::make_unique<CreateDestroy>(context, params);

		NAB_ASSERT(instance != nullptr, "created create_destroy test must be non-null");
		return instance;
	}

	std::unique_ptr<Test> create_transfer(Context& context, const Params& params) {
		validate_invariants(context);

		auto instance = std::make_unique<Transfer>(context, params);

		NAB_ASSERT(instance != nullptr, "created transfer test must be non-null");
		return instance;
	}

	std::unique_ptr<Test> create_pipeline_create(Context& context, const Params& params) {
		validate_invariants(context);

		auto instance = std::make_unique<PipelineCreate>(context, params);

		NAB_ASSERT(instance != nullptr, "created pipeline_create test must be non-null");
		return instance;
	}

	CreateDestroy::CreateDestroy(Context& owner_context, const Params& params) : context(owner_context), queue(owner_context.queue), config(create_destroy::parse(params)) {
		validate_invariants(context);
		NAB_ASSERT(config.count > 0, "create_destroy resource count must be positive");

		buffers.resize(config.count);
		textures.resize(config.count);
		if (config.texture) {
			descriptor = {
				.type = TEXTURE_2D,
				.dimensions = { config.edge, config.edge, 1 },
				.format = FORMAT_RGBA8_UNORM,
				.usage = USAGE_SAMPLED | USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST,
			};
			descriptor_size = gpuTextureSizeAlign(queue, descriptor);
			heap = alloc_descriptor_heap(context, config.count);
		}

		validate_invariants(*this);
	}

	CreateDestroy::~CreateDestroy() {
		validate_invariants(*this);

		gpuWaitIdleEXT(queue);
		if (heap != nullptr) {
			gpuFree(queue, heap);
			heap = nullptr;
		}

		NAB_ASSERT(heap == nullptr, "released create_destroy descriptor heap must be null");
	}

	FrameResult CreateDestroy::frame(uint64_t /*index*/) {
		validate_invariants(*this);

		FrameResult result;
		const auto start_time = std::chrono::steady_clock::now();
		if (config.texture) {
			churn_textures(*this);
		} else {
			churn_buffers(*this);
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> CreateDestroy::drain() {
		validate_invariants(*this);

		return { };
	}

	Image CreateDestroy::readback() {
		validate_invariants(*this);

		const std::vector<uint32_t> data = create_destroy::pattern(config);
		if (config.texture) {
			Texture texture = create_texture(queue, config.edge, config.edge, descriptor.usage);
			NAB_DEFER(free_texture(queue, texture));

			upload_texture(queue, texture, data.data());
			const Image output = read_texture(context, texture);

			NAB_ASSERT(output.rgba.size() == data.size() * sizeof(uint32_t), "texture readback byte count must match pattern");
			return words_image(output.rgba.data(), output.rgba.size());
		}
		gpu* buffer = upload_gpu(queue, data.data(), config.bytes);
		NAB_DEFER(gpuFree(queue, buffer));

		const std::vector<uint8_t> output = read_memory(context, buffer, config.bytes);

		NAB_ASSERT(output.size() == config.bytes, "buffer readback byte count must match configured bytes");
		return words_image(output.data(), output.size());
	}

	Transfer::Transfer(Context& owner_context, const Params& params) : context(owner_context), queue(owner_context.queue), config(transfer::parse(params)), host(transfer::pattern(config)) {
		validate_invariants(context);
		NAB_ASSERT(config.bytes > 0, "transfer byte size must be positive");

		bool committed = false;
		NAB_DEFER(if (!committed) { release_transfer_resources(*this); });

		if (config.upload) {
			device = upload_gpu(queue, nullptr, config.bytes);
			staging = gpuMalloc(queue, config.bytes, kTransferStagingAlignmentBytes, MEMORY_DEFAULT);
		} else {
			device = upload_gpu(queue, host.data(), config.bytes);
			std::fill(host.begin(), host.end(), 0u);
			staging = gpuMalloc(queue, config.bytes, kTransferStagingAlignmentBytes, MEMORY_READBACK);
		}
		if (staging == nullptr) { throw std::runtime_error("gpuMalloc failed"); }
		staging_gpu = gpuHostToDevicePointer(queue, staging);
		committed = true;

		validate_invariants(*this);
	}

	Transfer::~Transfer() {
		validate_invariants(*this);

		release_transfer_resources(*this);
	}

	FrameResult Transfer::frame(uint64_t /*index*/) {
		validate_invariants(*this);

		FrameResult result;
		const auto start_time = std::chrono::steady_clock::now();
		GpuCommandBuffer* command_buffer = gpuStartCommandRecording(queue);
		if (config.upload) {
			std::memcpy(staging, host.data(), config.bytes);
			gpuSyncMemoryEXT(command_buffer, staging_gpu); // no-op except on WebGPU
			gpuMemCpy(command_buffer, device, staging_gpu, config.bytes);
			gpuBarrier(command_buffer, STAGE_TRANSFER, STAGE_ALL);
		} else {
			gpuMemCpy(command_buffer, staging_gpu, device, config.bytes);
			gpuSyncMemoryEXT(command_buffer, staging_gpu);
		}
		wait(queue, submit_checked(queue, command_buffer));
		if (!config.upload) { std::memcpy(host.data(), staging, config.bytes); }
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Transfer::drain() {
		validate_invariants(*this);

		return { };
	}

	Image Transfer::readback() {
		validate_invariants(*this);

		check_errors(context);
		if (!config.upload) { return words_image(host.data(), config.bytes); }
		const std::vector<uint8_t> output = read_memory(context, device, config.bytes);

		NAB_ASSERT(output.size() == config.bytes, "transfer readback size must match configured bytes");
		return words_image(output.data(), output.size());
	}

	PipelineCreate::PipelineCreate(Context& owner_context, const Params& params) : context(owner_context), queue(owner_context.queue), config(pipeline_create::parse(params)) {
		validate_invariants(context);

		bool committed = false;
		NAB_DEFER(if (!committed) { release_pipeline_create_resources(*this); });

		add_module("nab_common", embedded(nab_common_src));
		add_module("salted_common", embedded(salted_common_src));
		add_module("postprocess_common", embedded(postprocess_common_src));
		if constexpr (Context::kLazyGraphicsPipeline) {
			if (config.graphics) {
				dummy_target = create_texture(queue, 1, 1, USAGE_COLOR_ATTACHMENT);
				const std::array<uint32_t, 3> host_indices = { 0, 1, 2 };
				dummy_indices = upload_gpu(queue, host_indices.data(), sizeof(host_indices));
			}
		}
		committed = true;

		validate_invariants(*this);
	}

	PipelineCreate::~PipelineCreate() {
		validate_invariants(*this);

		release_pipeline_create_resources(*this);
	}

	FrameResult PipelineCreate::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		// Format the salted source before starting the clock, matching specialization setup elsewhere.
		const std::string source = salted_shader_source(config, pipeline_create::salt(config, index));
		const auto start_time = std::chrono::steady_clock::now();
		GpuPipeline* pipeline = create_salted_pipeline(*this, source);
		if constexpr (Context::kLazyGraphicsPipeline) {
			if (config.graphics) {
				// Record a dummy draw and discard the command buffer to trigger lazy WebGPU pipeline creation.
				GpuCommandBuffer* command_buffer = gpuStartCommandRecording(queue);
				const GpuColorAttachment color {
					.texture = dummy_target.texture,
					.loadOp = LOAD_OP_DONT_CARE,
					.storeOp = STORE_OP_DONT_CARE,
				};
				const GpuRenderPassDesc pass { .colorAttachments = { &color, 1 } };
				gpuBeginRenderPass(command_buffer, pass);
				gpuSetPipeline(command_buffer, pipeline);
				gpuDrawIndexedInstanced(command_buffer, dummy_indices, dummy_indices, dummy_indices, 3, 1);
				gpuEndRenderPass(command_buffer);
				gpuFreeCommandBuffer(command_buffer);
			}
		}
		gpuFreePipeline(queue, pipeline);
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> PipelineCreate::drain() {
		validate_invariants(*this);

		return { };
	}

	Image PipelineCreate::readback() {
		validate_invariants(*this);

		GpuPipeline* pipeline = create_salted_pipeline(*this, salted_shader_source(config, 0));
		NAB_DEFER(gpuFreePipeline(queue, pipeline));

		if (config.graphics) {
			const uint32_t edge = pipeline_create::kGraphicsEdge;
			Texture target = create_texture(queue, edge, edge, USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC);
			NAB_DEFER(free_texture(queue, target));

			std::vector<void*> owned;
			NAB_DEFER(for (void* pointer : owned) { gpuFree(queue, pointer); });

			const std::array<uint32_t, 3> host_indices = { 0, 1, 2 };
			gpu* index_gpu = upload_default(queue, host_indices.data(), sizeof(host_indices), owned);
			GpuCommandBuffer* command_buffer = gpuStartCommandRecording(queue);
			const GpuColorAttachment color {
				.texture = target.texture,
				.loadOp = LOAD_OP_CLEAR,
				.storeOp = STORE_OP_STORE,
				.clearValue = { 0, 0, 0, 0 },
			};
			const GpuRenderPassDesc pass { .colorAttachments = { &color, 1 } };
			gpuBeginRenderPass(command_buffer, pass);
			gpuSetPipeline(command_buffer, pipeline);
			gpuDrawIndexedInstanced(command_buffer, index_gpu, index_gpu, index_gpu, 3, 1);
			gpuEndRenderPass(command_buffer);
			wait(queue, submit_checked(queue, command_buffer));
			const Image output = read_texture(context, target);

			NAB_ASSERT(output.width == edge, "graphics pipeline readback width must match verification edge");
			NAB_ASSERT(output.height == edge, "graphics pipeline readback height must match verification edge");
			return output;
		}

		const size_t output_bytes = static_cast<size_t>(pipeline_create::kComputeWords) * sizeof(uint32_t);
		gpu* output_gpu = upload_gpu(queue, nullptr, output_bytes);
		NAB_DEFER(gpuFree(queue, output_gpu));

		GpuCommandBuffer* command_buffer = gpuStartCommandRecording(queue);
		gpuSetPipeline(command_buffer, pipeline);
		gpuDispatch(command_buffer, output_gpu, { 1, 1, 1 });
		wait(queue, submit_checked(queue, command_buffer));
		const std::vector<uint8_t> bytes = read_memory(context, output_gpu, output_bytes);

		NAB_ASSERT(bytes.size() == output_bytes, "compute pipeline readback must match word count");
		return words_image(bytes.data(), bytes.size());
	}

	// --- helpers ---

	static void churn_textures(CreateDestroy& state) {
		validate_invariants(state);
		NAB_ASSERT(state.config.texture, "churn_textures requires texture mode");

		for (uint32_t i = 0; i < state.config.count; ++i) {
			Texture& texture = state.textures[i];
			texture.memory = static_cast<gpu*>(gpuMalloc(state.queue, state.descriptor_size, MEMORY_TEXTURE));
			if (texture.memory == nullptr) { throw std::runtime_error("gpuMalloc(MEMORY_TEXTURE) failed"); }
			texture.texture = gpuCreateTexture(state.queue, state.descriptor, texture.memory);
			if (texture.texture == nullptr) { throw std::runtime_error("gpuCreateTexture failed"); }
			state.heap[i] = gpuTextureViewDescriptor(state.queue, texture.texture, GpuViewDesc { });
		}
		// Free in reverse order to avoid O(N^2) erase in no-api layout tracking.
		for (size_t i = state.textures.size(); i-- > 0;) {
			gpuFree(state.queue, state.textures[i].memory);
			state.textures[i] = { };
		}

		NAB_ASSERT(state.textures.front().memory == nullptr, "churned textures must all be cleared after teardown");
		NAB_ASSERT(state.textures.back().memory == nullptr, "last churned texture must be cleared after teardown");
	}

	static void churn_buffers(CreateDestroy& state) {
		validate_invariants(state);
		NAB_ASSERT(!state.config.texture, "churn_buffers requires buffer mode");

		for (gpu*& buffer : state.buffers) {
			buffer = static_cast<gpu*>(gpuMalloc(state.queue, state.config.bytes, kBufferAlignmentBytes, MEMORY_GPU));
			if (buffer == nullptr) { throw std::runtime_error("gpuMalloc(MEMORY_GPU) failed"); }
		}
		for (size_t i = state.buffers.size(); i-- > 0;) {
			gpuFree(state.queue, state.buffers[i]);
			state.buffers[i] = nullptr;
		}

		NAB_ASSERT(state.buffers.front() == nullptr, "churned buffers must all be cleared after teardown");
		NAB_ASSERT(state.buffers.back() == nullptr, "last churned buffer must be cleared after teardown");
	}

	static void validate_invariants(const CreateDestroy& state) {
		noapi::validate_invariants(state.context);
		NAB_ASSERT(state.queue == state.context.queue, "create_destroy queue must match context queue");
		NAB_ASSERT(state.buffers.size() == state.config.count, "buffer vector size must match count");
		NAB_ASSERT(state.textures.size() == state.config.count, "texture vector size must match count");
		NAB_ASSERT(!state.config.texture || state.heap != nullptr, "texture churn requires a descriptor heap");
		NAB_ASSERT(!state.config.texture || state.descriptor_size.size > 0, "texture churn requires positive texture size");
	}

	static void release_transfer_resources(Transfer& state) {
		NAB_ASSERT(state.queue != nullptr, "transfer queue must be non-null during teardown");

		gpuWaitIdleEXT(state.queue);
		if (state.staging != nullptr) {
			gpuFree(state.queue, state.staging);
			state.staging = nullptr;
		}
		if (state.device != nullptr) {
			gpuFree(state.queue, state.device);
			state.device = nullptr;
		}
		state.staging_gpu = nullptr;

		NAB_ASSERT(state.staging == nullptr, "released transfer staging pointer must be null");
		NAB_ASSERT(state.device == nullptr, "released transfer device pointer must be null");
	}

	static void validate_invariants(const Transfer& state) {
		noapi::validate_invariants(state.context);
		NAB_ASSERT(state.queue == state.context.queue, "transfer queue must match context queue");
		NAB_ASSERT(state.device != nullptr, "transfer device buffer must be allocated");
		NAB_ASSERT(state.staging != nullptr, "transfer staging buffer must be allocated");
		NAB_ASSERT(state.staging_gpu != nullptr, "transfer staging device pointer must be resolved");
		NAB_ASSERT(state.host.size() * sizeof(uint32_t) == state.config.bytes, "transfer host buffer size must match config");
	}

	static std::string salted_shader_source(const pipeline_create::Config& config, uint32_t salt) {
		const char* template_source = config.graphics ? kSaltedFragment : kSaltedCompute;
		const std::string source = std::vformat(template_source, std::make_format_args(salt));

		NAB_ASSERT(!source.empty(), "formatted salted shader source must be non-empty");
		return source;
	}

	static GpuPipeline* create_salted_pipeline(const PipelineCreate& state, const std::string& source) {
		NAB_ASSERT(state.queue != nullptr, "pipeline_create queue must be non-null");
		NAB_ASSERT(!source.empty(), "salted shader source must be non-empty");

		GpuPipeline* pipeline = nullptr;
		if (state.config.graphics) {
			const GpuColorTarget color { .format = FORMAT_RGBA8_UNORM };
			const GpuRasterDesc descriptor {
				.topology = TOPOLOGY_TRIANGLE_LIST,
				.cull = CULL_NONE,
				.colorTargets = { &color, 1 },
			};
			pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kFullscreenVertex), slang_bytes(source), descriptor);
		} else {
			pipeline = gpuCreateComputePipeline(state.queue, slang_bytes(source));
		}
		if (pipeline == nullptr) { throw std::runtime_error("pipeline creation failed (see the compiler diagnostics above)"); }

		NAB_ASSERT(pipeline != nullptr, "created salted pipeline must be non-null");
		return pipeline;
	}

	static void release_pipeline_create_resources(PipelineCreate& state) {
		NAB_ASSERT(state.queue != nullptr, "pipeline_create queue must be non-null during teardown");

		if constexpr (Context::kLazyGraphicsPipeline) {
			if (state.dummy_target.memory != nullptr || state.dummy_indices != nullptr) {
				gpuWaitIdleEXT(state.queue);
				free_texture(state.queue, state.dummy_target);
				if (state.dummy_indices != nullptr) {
					gpuFree(state.queue, state.dummy_indices);
					state.dummy_indices = nullptr;
				}
			}
		}

		NAB_ASSERT(state.dummy_target.memory == nullptr, "released dummy target memory must be null");
		NAB_ASSERT(state.dummy_indices == nullptr, "released dummy indices pointer must be null");
	}

	static void validate_invariants(const PipelineCreate& state) {
		noapi::validate_invariants(state.context);
		NAB_ASSERT(state.queue == state.context.queue, "pipeline_create queue must match context queue");
		if constexpr (Context::kLazyGraphicsPipeline) {
			if (state.config.graphics) {
				noapi::validate_invariants(state.dummy_target);
				NAB_ASSERT(state.dummy_indices != nullptr, "lazy graphics pipeline test requires dummy indices");
			}
		}
	}

} // namespace nab::noapi
