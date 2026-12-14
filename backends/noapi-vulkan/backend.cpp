#include "common.h"

#include <nab/tests/all.h>

#include <VkBootstrap.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <format>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nab {

	namespace noapi {

		static constexpr uint32_t kVulkanApiMinor = 4;
		static constexpr uint32_t kTimestampQueryCount = 2;

		[[nodiscard]] static vkdev::Requirements build_requirements();
		static void on_diagnostic(GpuQueue* queue, GPU_DIAGNOSTIC kind, GpuStringView message, void* userdata);
		static void record_unsupported(DiagnosticLog& diagnostics, std::string_view message);

		Context create_context(const BackendOptions& options) {
			Context context;
			context.diagnostics = std::make_unique<DiagnosticLog>();
			bool committed = false;
			NAB_DEFER(if (!committed) { destroy_context(context); });

			const vkdev::Requirements requirements = build_requirements();
			context.device = vkdev::create_device(options, requirements);

			context.suffix = apply_ablations();
			context.queue = gpuCreateQueue(context.device.instance, context.device.physical_device, context.device.device, context.device.queue, context.device.queue_family);
			if (context.queue == nullptr) { throw std::runtime_error("gpuCreateQueue failed"); }
			// Unsupported or emulated paths would mean the benchmark is not measuring what it claims.
			gpuSetDiagnosticCallbackEXT(context.queue, on_diagnostic, context.diagnostics.get());

			context.info = context.device.info;
			context.info.extra["framework"] = "no-api";
			context.info.extra["noapi_backend"] = "vulkan";
			record_ablations(context.queue, context.info);
			const GpuCapabilities capabilities = gpuGetCapabilitiesEXT(context.queue);
			context.info.extra["noapi_mesh_shaders"] = capabilities.mesh_shaders ? "true" : "false";
			context.info.extra["noapi_descriptor_heap_in_any_memory"] = capabilities.descriptor_heap_in_any_memory ? "true" : "false";
			committed = true;

			validate_invariants(context);
			NAB_ASSERT(context.queue != nullptr, "created no-api Vulkan queue must be non-null");
			return context;
		}

		void destroy_context(Context& context) {
			NAB_ASSERT(context.queue == nullptr || context.device.device != VK_NULL_HANDLE, "no-api queue requires a live Vulkan device");

			if (context.queue != nullptr) {
				gpuWaitIdleEXT(context.queue);
				gpuFreeQueue(context.queue);
				context.queue = nullptr;
			}
			vkdev::destroy_device(context.device);

			NAB_ASSERT(context.queue == nullptr, "destroyed no-api Vulkan queue must be null");
			NAB_ASSERT(context.device.device == VK_NULL_HANDLE, "destroyed Vulkan device must be null");
		}

		size_t min_heap_bytes(const Context& context) {
			validate_invariants(context);
			NAB_ASSERT(context.queue != nullptr, "Vulkan queue must be non-null when querying heap size");

			return static_cast<size_t>(context.queue->minimum_descriptor_heap_size);
		}

		void require_indirect(const Context& context) {
			validate_invariants(context);

			// Multi-draw indirect requires multiDrawIndirect, and per-draw object ids require drawIndirectFirstInstance.
			if (context.device.features.multiDrawIndirect == VK_FALSE) { throw Unsupported("device lacks multiDrawIndirect"); }
			if (context.device.features.drawIndirectFirstInstance == VK_FALSE) { throw Unsupported("device lacks drawIndirectFirstInstance"); }

			NAB_ASSERT(context.device.features.multiDrawIndirect != VK_FALSE, "multiDrawIndirect must be enabled");
			NAB_ASSERT(context.device.features.drawIndirectFirstInstance != VK_FALSE, "drawIndirectFirstInstance must be enabled");
		}

		void check_errors(Context& context) {
			validate_invariants(context);
			NAB_ASSERT(context.diagnostics != nullptr, "diagnostic log must be allocated before checking errors");

			const std::lock_guard lock(context.diagnostics->mutex);
			if (context.diagnostics->unsupported.empty()) { return; }
			const std::string message = context.diagnostics->unsupported.front();
			context.diagnostics->unsupported.clear();
			throw std::runtime_error("no-api reported unsupported operation: " + message);
		}

		void validate_invariants(const Context& context) {
			vkdev::validate_invariants(context.device);
			NAB_ASSERT(context.queue != nullptr, "no-api Vulkan queue must be initialized");
			NAB_ASSERT(context.diagnostics != nullptr, "no-api diagnostic log must be allocated");
			NAB_ASSERT(context.info.extra.contains("noapi_backend"), "device info must record noapi_backend");
			NAB_ASSERT(context.info.extra.contains("noapi_ablations"), "device info must record noapi_ablations");
		}

		FrameTimer::FrameTimer(Context& owner_context) : context(owner_context) {
			validate_invariants(context);

			const VkQueryPoolCreateInfo create_info {
				.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
				.queryType = VK_QUERY_TYPE_TIMESTAMP,
				.queryCount = kTimestampQueryCount,
			};
			const VkResult result = vkCreateQueryPool(context.device.device, &create_info, nullptr, &queries);
			if (result != VK_SUCCESS) { throw std::runtime_error(std::format("vkCreateQueryPool failed with VkResult {}", static_cast<int>(result))); }

			validate_invariants(*this);
			NAB_ASSERT(queries != VK_NULL_HANDLE, "created timestamp query pool must be non-null");
		}

		FrameTimer::~FrameTimer() {
			validate_invariants(*this);

			vkDestroyQueryPool(context.device.device, queries, nullptr);
			queries = VK_NULL_HANDLE;

			NAB_ASSERT(queries == VK_NULL_HANDLE, "destroyed Vulkan query pool must be null");
		}

		void begin_timer(FrameTimer& timer, GpuCommandBuffer* command_buffer) {
			validate_invariants(timer);
			NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");
			NAB_ASSERT(command_buffer->command_buffer != VK_NULL_HANDLE, "Vulkan command buffer must be non-null");

			const VkCommandBuffer vk_command_buffer = command_buffer->command_buffer;
			vkCmdResetQueryPool(vk_command_buffer, timer.queries, 0, kTimestampQueryCount);
			// ALL_COMMANDS waits for the previous frame so the interval covers this frame alone.
			vkCmdWriteTimestamp2(vk_command_buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timer.queries, 0);
		}

		void end_timer(FrameTimer& timer, GpuCommandBuffer* command_buffer) {
			validate_invariants(timer);
			NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");
			NAB_ASSERT(command_buffer->command_buffer != VK_NULL_HANDLE, "Vulkan command buffer must be non-null");

			vkCmdWriteTimestamp2(command_buffer->command_buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timer.queries, 1);
		}

		void mark_timer_submitted(FrameTimer& timer) {
			validate_invariants(timer);
			NAB_ASSERT(timer.queries != VK_NULL_HANDLE, "submitted Vulkan timer must hold a query pool");
		}

		double read_timer_ns(FrameTimer& timer) {
			validate_invariants(timer);

			std::array<uint64_t, kTimestampQueryCount> timestamps { };
			const VkResult result = vkGetQueryPoolResults(timer.context.device.device, timer.queries, 0, kTimestampQueryCount, sizeof(timestamps), timestamps.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
			if (result != VK_SUCCESS) { throw std::runtime_error(std::format("vkGetQueryPoolResults failed with VkResult {}", static_cast<int>(result))); }
			const uint64_t mask = timer.context.device.timestamp_mask;
			const uint64_t ticks = ((timestamps[1] & mask) - (timestamps[0] & mask)) & mask;
			const double elapsed_ns = static_cast<double>(ticks) * timer.context.device.timestamp_period_ns;

			NAB_ASSERT(elapsed_ns >= 0.0, "elapsed GPU time must be non-negative");
			NAB_ASSERT(std::isfinite(elapsed_ns), "elapsed GPU time must be finite");
			return elapsed_ns;
		}

		void validate_invariants(const FrameTimer& timer) {
			noapi::validate_invariants(timer.context);
			NAB_ASSERT(timer.queries != VK_NULL_HANDLE, "Vulkan timestamp query pool must be allocated");
		}

		// --- helpers ---

		static vkdev::Requirements build_requirements() {
			vkdev::Requirements requirements;
			requirements.api_minor = kVulkanApiMinor; // matches gpuSetupDefaultVulkanEXT
			requirements.features = gpuEnableRequiredVulkanFeaturesEXT({ });
			requirements.features11 = gpuEnableRequiredVulkan11FeaturesEXT({ });
			requirements.features12 = gpuEnableRequiredVulkan12FeaturesEXT({ });
			requirements.features13 = gpuEnableRequiredVulkan13FeaturesEXT({ });
			requirements.features14 = gpuEnableRequiredVulkan14FeaturesEXT({ });
			const GpuCStringSpan required_extensions = gpuRequiredVulkanDeviceExtensionsEXT();
			requirements.extensions.assign(required_extensions.begin(), required_extensions.end());
			requirements.device_pnext = gpuRequiredVulkanDeviceCreateInfoPnextEXT();
			// Request the same optional features as the raw Vulkan baseline and gpuSetupDefaultVulkanEXT.
			requirements.optional_features.multiDrawIndirect = VK_TRUE;
			requirements.optional_features.drawIndirectFirstInstance = VK_TRUE;
			requirements.optional_features.textureCompressionBC = VK_TRUE;
			requirements.optional_features.textureCompressionETC2 = VK_TRUE;
			requirements.optional_features.textureCompressionASTC_LDR = VK_TRUE;
			requirements.optional_features.samplerAnisotropy = VK_TRUE;
			requirements.optional_features.dualSrcBlend = VK_TRUE;
			// Enable optional extensions no-api inspects, omitting swapchain since benchmarks are headless.
			requirements.configure = [](vkb::PhysicalDevice& physical_device) {
				const VkPhysicalDeviceMeshShaderFeaturesEXT mesh_features {
					.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
					.meshShader = VK_TRUE,
				};
				if (physical_device.enable_extension_features_if_present(mesh_features)) { (void)physical_device.enable_extension_if_present("VK_EXT_mesh_shader"); }
				if (physical_device.enable_extension_if_present(VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME)) {
					const VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR unified_layouts {
						.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR,
						.unifiedImageLayouts = VK_TRUE,
					};
					(void)physical_device.enable_extension_features_if_present(unified_layouts);
				}
			};

			NAB_ASSERT(requirements.api_minor == kVulkanApiMinor, "Vulkan requirements must target 1.4");
			NAB_ASSERT(!requirements.extensions.empty(), "no-api Vulkan requires device extensions");
			return requirements;
		}

		static void on_diagnostic(GpuQueue* /*queue*/, GPU_DIAGNOSTIC kind, GpuStringView message, void* userdata) {
			NAB_ASSERT(message.data() != nullptr || message.empty(), "diagnostic message pointer must be non-null");
			NAB_ASSERT(userdata != nullptr, "diagnostic callback userdata must be non-null");

			const char* label = kind == GPU_DIAGNOSTIC_UNSUPPORTED ? "unsupported" : "emulated";
			std::fprintf(stderr, "[no-api %s] %.*s\n", label, static_cast<int>(message.size()), message.data());
			if (kind == GPU_DIAGNOSTIC_UNSUPPORTED) { record_unsupported(*static_cast<DiagnosticLog*>(userdata), { message.data(), message.size() }); }
		}

		static void record_unsupported(DiagnosticLog& diagnostics, std::string_view message) {
			NAB_ASSERT(!message.empty(), "unsupported diagnostic message must be non-empty");

			const std::lock_guard lock(diagnostics.mutex);
			diagnostics.unsupported.emplace_back(message);

			NAB_ASSERT(!diagnostics.unsupported.empty(), "unsupported diagnostic log must be non-empty after recording");
		}

	} // namespace noapi

	namespace {

		struct NoapiVulkanBackend final : Backend {
			noapi::Context context;

			explicit NoapiVulkanBackend(const BackendOptions& options) : context(noapi::create_context(options)) {
				noapi::validate_invariants(context);
				NAB_ASSERT(context.queue != nullptr, "Vulkan backend context must own a queue");
			}

			~NoapiVulkanBackend() override {
				noapi::destroy_context(context);

				NAB_ASSERT(context.queue == nullptr, "destroyed Vulkan backend queue must be null");
			}

			std::string name() const override {
				noapi::validate_invariants(context);

				const std::string backend_name = "noapi-vulkan" + context.suffix;

				NAB_ASSERT(!backend_name.empty(), "Vulkan backend name must be non-empty");
				return backend_name;
			}

			DeviceInfo device_info() const override {
				noapi::validate_invariants(context);

				NAB_ASSERT(context.info.api == "vulkan", "Vulkan backend device info API must be vulkan");
				return context.info;
			}

			std::vector<std::string> tests() const override {
				noapi::validate_invariants(context);

				const std::vector<std::string> available = all_tests();

				NAB_ASSERT(!available.empty(), "backend test list must be non-empty");
				return available;
			}

			std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
				noapi::validate_invariants(context);
				NAB_ASSERT(!test.empty(), "test name must be non-empty");

				if (test == drawcalls::kName) { return noapi::create_drawcalls(context, params); }
				if (compute::is_compute(test)) { return noapi::create_compute(context, test, params); }
				if (test == binding_changes::kName) { return noapi::create_binding_changes(context, params); }
				if (test == create_destroy::kName) { return noapi::create_create_destroy(context, params); }
				if (test == transfer::kName) { return noapi::create_transfer(context, params); }
				if (test == postprocess::kName) { return noapi::create_postprocess(context, params); }
				if (test == pipeline_create::kName) { return noapi::create_pipeline_create(context, params); }
				if (test == sponza::kName) { return noapi::create_sponza(context, params); }
				if (test == bistro::kName) { return noapi::create_bistro(context, params); }
				throw Unsupported("noapi-vulkan backend does not implement '" + test + "'");
			}
		};

	} // namespace

	std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
		auto backend = std::make_unique<NoapiVulkanBackend>(options);

		NAB_ASSERT(backend != nullptr, "created Vulkan backend must be non-null");
		return backend;
	}

} // namespace nab
