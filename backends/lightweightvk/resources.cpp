/// LightweightVK create_destroy and transfer microbenchmarks.
///
/// The create_destroy test measures createBuffer for device-local storage buffers or createTexture for sampled textures with bindless descriptor updates.
/// For textures, setup warms the bindless descriptor set across two in-flight batches and paces retirement outside the timer for deterministic reclamation.
/// The transfer test uses a persistent HostVisible staging buffer with cmdCopyBuffer and one waited submission per frame for symmetric upload and readback.

#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/transfer.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace nab::lvkb {

	namespace {

		struct ResourceSlot {
			lvk::SubmitHandle submit_handle;
			bool pending = false;
		};

		struct CreateDestroyTest final : Test {
			Context& context;
			create_destroy::Config config;
			std::vector<lvk::Holder<lvk::BufferHandle>> buffers;
			std::vector<lvk::Holder<lvk::TextureHandle>> textures;
			std::array<ResourceSlot, Frames::kInFlight> slots { };

			CreateDestroyTest(Context& owner_context, const Params& params);
			~CreateDestroyTest() override;

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

		struct TransferTest final : Test {
			Context& context;
			transfer::Config config;
			std::vector<uint32_t> host;
			lvk::Holder<lvk::BufferHandle> device_buffer;
			lvk::Holder<lvk::BufferHandle> staging_buffer;

			TransferTest(Context& owner_context, const Params& params);

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	static void warm_bindless_textures(CreateDestroyTest& test);
	static void wait_and_clear_slots(CreateDestroyTest& test);
	static void validate_invariants(const CreateDestroyTest& test);
	static void validate_invariants(const TransferTest& test);

	std::unique_ptr<Test> create_create_destroy(Context& context, const Params& params) {
		validate_invariants(context);

		std::unique_ptr<Test> created = std::make_unique<CreateDestroyTest>(context, params);

		NAB_ASSERT(created != nullptr, "created create_destroy test must be non-null");
		return created;
	}

	std::unique_ptr<Test> create_transfer(Context& context, const Params& params) {
		validate_invariants(context);

		std::unique_ptr<Test> created = std::make_unique<TransferTest>(context, params);

		NAB_ASSERT(created != nullptr, "created transfer test must be non-null");
		return created;
	}

	CreateDestroyTest::CreateDestroyTest(Context& owner_context, const Params& params) : context(owner_context), config(create_destroy::parse(params)) {
		validate_invariants(context);
		NAB_ASSERT(config.count > 0, "create_destroy batch count must be positive");

		buffers.resize(config.count);
		textures.resize(config.count);
		if (config.texture) { warm_bindless_textures(*this); }

		validate_invariants(*this);
	}

	CreateDestroyTest::~CreateDestroyTest() { wait_and_clear_slots(*this); }

	FrameResult CreateDestroyTest::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		ResourceSlot& slot = slots[index % Frames::kInFlight];
		if (slot.pending) {
			context.lvk_context->wait(slot.submit_handle);
			slot.pending = false;
		}
		const auto start_time = std::chrono::steady_clock::now();
		lvk::Result lvk_result;
		if (config.texture) {
			for (lvk::Holder<lvk::TextureHandle>& texture : textures) {
				texture = context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { config.edge, config.edge, 1 }, .usage = lvk::TextureUsageBits_Sampled }, nullptr, &lvk_result);
				check_result(lvk_result, "createTexture");
			}
			for (lvk::Holder<lvk::TextureHandle>& texture : textures) { texture.reset(); }
		} else {
			for (lvk::Holder<lvk::BufferHandle>& buffer : buffers) {
				buffer = context.lvk_context->createBuffer({ .usage = lvk::BufferUsageBits_Storage, .storage = lvk::StorageType_Device, .size = config.bytes }, nullptr, &lvk_result);
				check_result(lvk_result, "createBuffer");
			}
			for (lvk::Holder<lvk::BufferHandle>& buffer : buffers) { buffer.reset(); }
		}
		slot.submit_handle = context.lvk_context->submit(context.lvk_context->acquireCommandBuffer());
		slot.pending = true;
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		NAB_ASSERT(slot.pending, "submitted create_destroy slot must be marked pending");
		return result;
	}

	std::vector<GpuSample> CreateDestroyTest::drain() {
		validate_invariants(*this);

		wait_and_clear_slots(*this);

		validate_invariants(*this);
		return { };
	}

	nab::Image CreateDestroyTest::readback() {
		validate_invariants(*this);

		const std::vector<uint32_t> pattern = create_destroy::pattern(config);
		if (config.texture) {
			lvk::Result lvk_result;
			const lvk::Holder<lvk::TextureHandle> texture = context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { config.edge, config.edge, 1 }, .usage = lvk::TextureUsageBits_Sampled, .data = pattern.data() }, nullptr, &lvk_result);
			check_result(lvk_result, "createTexture");
			const nab::Image downloaded = read_texture(context, texture, config.edge, config.edge);
			nab::Image image = words_image(downloaded.rgba.data(), downloaded.rgba.size());

			NAB_ASSERT(!image.rgba.empty(), "texture create_destroy readback must be non-empty");
			return image;
		}
		const lvk::Holder<lvk::BufferHandle> buffer = create_device_buffer(context, config.bytes, pattern.data());
		const std::vector<uint8_t> downloaded = read_buffer(context, buffer, config.bytes);
		nab::Image image = words_image(downloaded.data(), downloaded.size());

		NAB_ASSERT(!image.rgba.empty(), "buffer create_destroy readback must be non-empty");
		return image;
	}

	TransferTest::TransferTest(Context& owner_context, const Params& params) : context(owner_context), config(transfer::parse(params)), host(transfer::pattern(config)) {
		validate_invariants(context);
		NAB_ASSERT(config.bytes > 0, "transfer byte size must be positive");

		lvk::Result lvk_result;
		staging_buffer = context.lvk_context->createBuffer({ .usage = lvk::BufferUsageBits_Storage, .storage = lvk::StorageType_HostVisible, .size = config.bytes }, nullptr, &lvk_result);
		check_result(lvk_result, "createBuffer");
		if (config.upload) {
			device_buffer = create_device_buffer(context, config.bytes);
		} else {
			device_buffer = create_device_buffer(context, config.bytes, host.data());
			std::fill(host.begin(), host.end(), 0u);
		}
		finish(context);

		validate_invariants(*this);
	}

	FrameResult TransferTest::frame(uint64_t /*index*/) {
		validate_invariants(*this);

		FrameResult result;
		const auto start_time = std::chrono::steady_clock::now();
		if (config.upload) {
			check_result(context.lvk_context->upload(staging_buffer, host.data(), config.bytes), "upload");
			lvk::ICommandBuffer& command_buffer = context.lvk_context->acquireCommandBuffer();
			command_buffer.cmdCopyBuffer(staging_buffer, device_buffer, 0, 0, config.bytes);
			context.lvk_context->wait(context.lvk_context->submit(command_buffer));
		} else {
			lvk::ICommandBuffer& command_buffer = context.lvk_context->acquireCommandBuffer();
			command_buffer.cmdCopyBuffer(device_buffer, staging_buffer, 0, 0, config.bytes);
			context.lvk_context->wait(context.lvk_context->submit(command_buffer));
			check_result(context.lvk_context->download(staging_buffer, host.data(), config.bytes, 0), "download");
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU transfer time must be non-negative");
		validate_invariants(*this);
		return result;
	}

	std::vector<GpuSample> TransferTest::drain() {
		validate_invariants(*this);

		return { };
	}

	nab::Image TransferTest::readback() {
		validate_invariants(*this);

		if (!config.upload) {
			nab::Image image = words_image(host.data(), config.bytes);

			NAB_ASSERT(!image.rgba.empty(), "readback transfer image must be non-empty");
			return image;
		}
		const std::vector<uint8_t> downloaded = read_buffer(context, device_buffer, config.bytes);
		nab::Image image = words_image(downloaded.data(), downloaded.size());

		NAB_ASSERT(!image.rgba.empty(), "upload transfer readback image must be non-empty");
		return image;
	}

	// --- helpers ---

	// Warm lvk's bindless descriptor set across two batches so createTexture and destroy patch slots live.
	static void warm_bindless_textures(CreateDestroyTest& test) {
		validate_invariants(test.context);
		NAB_ASSERT(test.config.texture, "bindless warmup only applies to texture mode");
		NAB_ASSERT(test.config.count > 0, "bindless warmup requires a positive batch count");

		lvk::Result lvk_result;
		std::vector<lvk::Holder<lvk::TextureHandle>> warm_textures(Frames::kInFlight * test.config.count);
		for (lvk::Holder<lvk::TextureHandle>& texture : warm_textures) {
			texture = test.context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { 1, 1, 1 }, .usage = lvk::TextureUsageBits_Sampled }, nullptr, &lvk_result);
			check_result(lvk_result, "createTexture");
		}
		lvk::Holder<lvk::TextureHandle> target = test.context.lvk_context->createTexture({ .format = lvk::Format_RGBA_UN8, .dimensions = { 1, 1, 1 }, .usage = lvk::TextureUsageBits_Attachment }, nullptr, &lvk_result);
		check_result(lvk_result, "createTexture");
		lvk::RenderPass render_pass;
		render_pass.color[0] = { .loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_DontCare };
		lvk::Framebuffer framebuffer;
		framebuffer.color[0].texture = target;
		lvk::ICommandBuffer& command_buffer = test.context.lvk_context->acquireCommandBuffer();
		command_buffer.cmdBeginRendering(render_pass, framebuffer);
		command_buffer.cmdEndRendering();
		test.context.lvk_context->wait(test.context.lvk_context->submit(command_buffer));
		warm_textures.clear();
		target.reset();
		finish(test.context);

		NAB_ASSERT(warm_textures.empty(), "warmup textures must be released after descriptor set initialization");
	}

	static void wait_and_clear_slots(CreateDestroyTest& test) {
		validate_invariants(test);

		test.context.lvk_context->wait({ });
		for (ResourceSlot& slot : test.slots) { slot.pending = false; }

		for (const ResourceSlot& slot : test.slots) { NAB_ASSERT(!slot.pending, "create_destroy slot must be idle after waiting"); }
	}

	static void validate_invariants(const CreateDestroyTest& test) {
		lvkb::validate_invariants(test.context);
		NAB_ASSERT(test.config.count > 0, "create_destroy batch count must be positive");
		NAB_ASSERT(test.buffers.size() == test.config.count, "buffer vector size must match batch count");
		NAB_ASSERT(test.textures.size() == test.config.count, "texture vector size must match batch count");
		if (test.config.texture) {
			NAB_ASSERT(test.config.edge > 0, "texture create_destroy edge must be positive");
		} else {
			NAB_ASSERT(test.config.bytes > 0, "buffer create_destroy byte size must be positive");
		}
	}

	static void validate_invariants(const TransferTest& test) {
		lvkb::validate_invariants(test.context);
		NAB_ASSERT(test.config.bytes > 0, "transfer byte size must be positive");
		NAB_ASSERT(test.host.size() * sizeof(uint32_t) == test.config.bytes, "host vector byte size must match transfer size");
		NAB_ASSERT(test.device_buffer.valid(), "transfer device buffer must be initialized");
		NAB_ASSERT(test.staging_buffer.valid(), "transfer staging buffer must be initialized");
	}

} // namespace nab::lvkb
