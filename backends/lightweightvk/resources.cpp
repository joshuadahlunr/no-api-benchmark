// LightweightVK create_destroy and transfer.
//
// create_destroy: createBuffer for a device-local storage buffer, createTexture for a sampled texture
// (which also makes its view and patches the live bindless descriptor set once initialized). For the
// texture variant, setup runs one empty render pass sized for two in-flight batches so lvk's bindless
// descriptor set is active as in a running app; each frame ends with an empty submit and paces
// retirement across two in-flight submits outside the timer so deferred destructions reclaim
// deterministically instead of bursting every 64 frames.
// transfer: a persistent HostVisible staging buffer with cmdCopyBuffer to/from the device buffer in
// one submission per frame, waited on before returning (symmetric for upload and readback, avoiding
// both IContext::upload's second submit via finish() and the 128 MiB staging ring limit).

#include "tests.h"

#include <nab/tests/create_destroy.h>
#include <nab/tests/transfer.h>

#include <array>
#include <chrono>

namespace nab::lvkb {

namespace {

class CreateDestroy final : public Test {
public:
	CreateDestroy(Context& ctx, const Params& params) : ctx_(ctx), cfg_(create_destroy::parse(params)) {
		buffers_.resize(cfg_.count);
		textures_.resize(cfg_.count);
		if(cfg_.texture) {
			// Warm lvk's bindless descriptor set to hold two in-flight batches of textures so
			// writeTextureDescriptor() patches slots live inside createTexture()/destroy() as in a real app.
			lvk::Result r;
			std::vector<lvk::Holder<lvk::TextureHandle>> warm(Frames::kInFlight * cfg_.count);
			for(auto& t: warm) {
				t = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {1, 1, 1}, .usage = lvk::TextureUsageBits_Sampled}, nullptr, &r);
				check(r, "createTexture");
			}
			auto target = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {1, 1, 1}, .usage = lvk::TextureUsageBits_Attachment}, nullptr, &r);
			check(r, "createTexture");
			lvk::RenderPass pass;
			pass.color[0] = {.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_DontCare};
			lvk::Framebuffer fb;
			fb.color[0].texture = target;
			auto& cmd = ctx_.ctx->acquireCommandBuffer();
			cmd.cmdBeginRendering(pass, fb);
			cmd.cmdEndRendering();
			ctx_.ctx->wait(ctx_.ctx->submit(cmd));
			warm.clear();
			target.reset();
			ctx_.finish();
		}
	}

	~CreateDestroy() override { drain(); }

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		auto& slot = slots_[index % Frames::kInFlight];
		if(slot.pending) {
			ctx_.ctx->wait(slot.handle);
			slot.pending = false;
		}
		auto t0 = std::chrono::steady_clock::now();
		lvk::Result r;
		if(cfg_.texture) {
			for(auto& t: textures_) {
				t = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {cfg_.edge, cfg_.edge, 1}, .usage = lvk::TextureUsageBits_Sampled}, nullptr, &r);
				check(r, "createTexture");
			}
			for(auto& t: textures_) t.reset();
		} else {
			for(auto& b: buffers_) {
				b = ctx_.ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage, .storage = lvk::StorageType_Device, .size = cfg_.bytes}, nullptr, &r);
				check(r, "createBuffer");
			}
			for(auto& b: buffers_) b.reset();
		}
		slot.handle = ctx_.ctx->submit(ctx_.ctx->acquireCommandBuffer());
		slot.pending = true;
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override {
		ctx_.ctx->wait({});
		for(auto& slot: slots_) slot.pending = false;
		return {};
	}

	nab::Image readback() override {
		auto data = create_destroy::pattern(cfg_);
		if(cfg_.texture) {
			lvk::Result r;
			auto texture = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {cfg_.edge, cfg_.edge, 1},
				.usage = lvk::TextureUsageBits_Sampled, .data = data.data()}, nullptr, &r);
			check(r, "createTexture");
			auto out = ctx_.read_texture(texture, cfg_.edge, cfg_.edge);
			return words_image(out.rgba.data(), out.rgba.size());
		}
		auto buffer = ctx_.device_buffer(cfg_.bytes, data.data());
		auto out = ctx_.read_buffer(buffer, cfg_.bytes);
		return words_image(out.data(), out.size());
	}

private:
	struct Slot {
		lvk::SubmitHandle handle;
		bool pending = false;
	};

	Context& ctx_;
	create_destroy::Config cfg_;
	std::vector<lvk::Holder<lvk::BufferHandle>> buffers_;
	std::vector<lvk::Holder<lvk::TextureHandle>> textures_;
	std::array<Slot, Frames::kInFlight> slots_{};
};

class Transfer final : public Test {
public:
	Transfer(Context& ctx, const Params& params) : ctx_(ctx), cfg_(transfer::parse(params)), host_(transfer::pattern(cfg_)) {
		lvk::Result r;
		staging_ = ctx_.ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage, .storage = lvk::StorageType_HostVisible, .size = cfg_.bytes}, nullptr, &r);
		check(r, "createBuffer");
		if(cfg_.upload) {
			device_ = ctx_.device_buffer(cfg_.bytes);
		} else {
			device_ = ctx_.device_buffer(cfg_.bytes, host_.data());
			std::fill(host_.begin(), host_.end(), 0u);
		}
		ctx_.finish();
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		if(cfg_.upload) {
			check(ctx_.ctx->upload(staging_, host_.data(), cfg_.bytes), "upload");
			auto& cmd = ctx_.ctx->acquireCommandBuffer();
			cmd.cmdCopyBuffer(staging_, device_, 0, 0, cfg_.bytes);
			ctx_.ctx->wait(ctx_.ctx->submit(cmd));
		} else {
			auto& cmd = ctx_.ctx->acquireCommandBuffer();
			cmd.cmdCopyBuffer(device_, staging_, 0, 0, cfg_.bytes);
			ctx_.ctx->wait(ctx_.ctx->submit(cmd));
			check(ctx_.ctx->download(staging_, host_.data(), cfg_.bytes, 0), "download");
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		if(!cfg_.upload) return words_image(host_.data(), cfg_.bytes);
		auto out = ctx_.read_buffer(device_, cfg_.bytes);
		return words_image(out.data(), out.size());
	}

private:
	Context& ctx_;
	transfer::Config cfg_;
	std::vector<uint32_t> host_;
	lvk::Holder<lvk::BufferHandle> device_, staging_;
};

}  // namespace

std::unique_ptr<Test> create_create_destroy(Context& ctx, const Params& params) {
	return std::make_unique<CreateDestroy>(ctx, params);
}

std::unique_ptr<Test> create_transfer(Context& ctx, const Params& params) {
	return std::make_unique<Transfer>(ctx, params);
}

}  // namespace nab::lvkb
