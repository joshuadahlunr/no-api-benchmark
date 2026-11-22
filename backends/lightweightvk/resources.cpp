// LightweightVK create_destroy and transfer.
//
// create_destroy: createBuffer for a device-local storage buffer, createTexture for a sampled texture
// (which also makes its view and registers it in the bindless set). lvk defers destruction, and its
// bindless descriptor update, to its next submit, so each frame ends with an empty submit: that is
// where the cost lvk moved lands, and without it nothing would ever be freed in a test that never
// submits. The submit itself is work the raw Vulkan baseline does not do.
// transfer: lvk's own paths. Upload is IContext::upload, which copies through lvk's staging ring and
// submits; the frame then waits for the queue to reach it. Readback is cmdCopyBuffer into a host
// visible buffer made once, a wait, and IContext::download.

#include "tests.h"

#include <nab/tests/create_destroy.h>
#include <nab/tests/transfer.h>

#include <chrono>

namespace nab::lvkb {

namespace {

class CreateDestroy final : public Test {
public:
	CreateDestroy(Context& ctx, const Params& params) : ctx_(ctx), cfg_(create_destroy::parse(params)) {
		buffers_.resize(cfg_.count);
		textures_.resize(cfg_.count);
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		lvk::Result r;
		if(cfg_.texture) {
			for(auto& t: textures_) {
				t = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {cfg_.edge, cfg_.edge, 1}, .usage = lvk::TextureUsageBits_Sampled}, "nab", &r);
				check(r, "createTexture");
			}
			for(auto& t: textures_) t.reset();
		} else {
			for(auto& b: buffers_) {
				b = ctx_.ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage, .storage = lvk::StorageType_Device, .size = cfg_.bytes}, "nab", &r);
				check(r, "createBuffer");
			}
			for(auto& b: buffers_) b.reset();
		}
		ctx_.ctx->submit(ctx_.ctx->acquireCommandBuffer());
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override {
		ctx_.ctx->wait({});
		return {};
	}

	nab::Image readback() override {
		auto data = create_destroy::pattern(cfg_);
		if(cfg_.texture) {
			lvk::Result r;
			auto texture = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {cfg_.edge, cfg_.edge, 1},
				.usage = lvk::TextureUsageBits_Sampled, .data = data.data()}, "nab", &r);
			check(r, "createTexture");
			auto out = ctx_.read_texture(texture, cfg_.edge, cfg_.edge);
			return words_image(out.rgba.data(), out.rgba.size());
		}
		auto buffer = ctx_.device_buffer(cfg_.bytes, data.data());
		auto out = ctx_.read_buffer(buffer, cfg_.bytes);
		return words_image(out.data(), out.size());
	}

private:
	Context& ctx_;
	create_destroy::Config cfg_;
	std::vector<lvk::Holder<lvk::BufferHandle>> buffers_;
	std::vector<lvk::Holder<lvk::TextureHandle>> textures_;
};

class Transfer final : public Test {
public:
	Transfer(Context& ctx, const Params& params) : ctx_(ctx), cfg_(transfer::parse(params)), host_(transfer::pattern(cfg_)) {
		if(cfg_.upload) {
			device_ = ctx_.device_buffer(cfg_.bytes);
		} else {
			device_ = ctx_.device_buffer(cfg_.bytes, host_.data());
			lvk::Result r;
			staging_ = ctx_.ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage, .storage = lvk::StorageType_HostVisible, .size = cfg_.bytes}, "nab readback", &r);
			check(r, "createBuffer");
			std::fill(host_.begin(), host_.end(), 0u);
		}
		ctx_.finish();
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		if(cfg_.upload) {
			check(ctx_.ctx->upload(device_, host_.data(), cfg_.bytes), "upload");
			ctx_.finish();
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
