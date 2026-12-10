// NoGraphicsAPI create_destroy and transfer.
//
// create_destroy: the application-side suballocation NoGraphicsAPI leaves memory to, through its
// utility library (as VMA is for raw Vulkan): a buffer is a HeapAllocator range of one gpu_only heap;
// a texture is placed by a TextureAllocator in one TextureHeap (create_texture) with its sampled
// descriptor written to a heap slot (what sampling it takes), then freed (destroy_texture). The heaps
// are made once at setup. Nothing is submitted.
// transfer: symmetric reusable staging heap (cpu_visible for upload, readback for readback) +
// copy_memory + single barrier + wait, avoiding UploadQueue's extra pre-copy all_commands barrier and
// semaphore queries (falling back to UploadQueue only when bytes exceeds 64 MiB).

#include "tests.h"

#include <NoGraphicsAPIUtility/heap_allocator.hpp>
#include <NoGraphicsAPIUtility/texture_allocator.hpp>
#include <NoGraphicsAPIUtility/upload_queue.hpp>

#include <nab/tests/common.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/transfer.h>

#include <chrono>
#include <cstring>
#include <memory>

namespace nab::nga {

namespace {

class CreateDestroy final : public Test {
public:
	CreateDestroy(Context& ctx, const Params& params) : ctx_(ctx), cfg_(create_destroy::parse(params)) {
		allocations_.resize(cfg_.count);
		textures_.resize(cfg_.count);
		desc_ = {.extent = {cfg_.edge, cfg_.edge, 1}, .format = gpu::Format::rgba8_unorm,
			.usage = gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_source | gpu::TextureUsage::transfer_destination};
		// One heap each, room for every resource of a frame twice over, suballocated by the utility allocators
		if(cfg_.texture) {
			slot_ = ctx_.texture_slots.allocate(cfg_.count);
			const uint64_t align = gpu::get_device_caps(ctx_.device).texture_heap_alignment;
			const gpu::SizeAlign sa = gpu::get_texture_size_align(ctx_.device, desc_);
			if(!sa.size) fail("get_texture_size_align");
			const uint64_t size = (sa.size + align - 1) / align * align;
			texture_heap_ = gpu::create_texture_heap(ctx_.device, 2 * cfg_.count * size);
			if(!texture_heap_.owner) fail("create_texture_heap");
			texture_allocator_ = std::make_unique<gpu::TextureAllocator>(ctx_.device, texture_heap_, cfg_.count);
		} else {
			heap_ = gpu::create_gpu_heap(ctx_.device, 2 * cfg_.count * cfg_.bytes, gpu::MemoryType::gpu_only);
			if(!heap_.owner) fail("create_gpu_heap");
			allocator_ = std::make_unique<gpu::HeapAllocator>(heap_.range, cfg_.count);
		}
		check_errors("create_destroy setup");
	}

	~CreateDestroy() override {
		if(texture_allocator_)
			for(auto& t: textures_)
				if(t.texture) {
					texture_allocator_->free(t);
					t = {};
				}
		texture_allocator_.reset();
		allocator_.reset();
		if(texture_heap_.owner) gpu::destroy_texture_heap(texture_heap_);
		if(heap_.owner) gpu::destroy_gpu_heap(heap_);
		if(cfg_.texture) ctx_.texture_slots.release(slot_, cfg_.count);
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		if(cfg_.texture) {
			for(uint32_t i = 0; i < cfg_.count; ++i) {
				textures_[i] = texture_allocator_->allocate(desc_);
				if(!textures_[i].texture) fail("TextureAllocator::allocate");
				gpu::write_texture_descriptor(ctx_.texture_heap, slot_ + i, textures_[i].texture, gpu::TextureDescriptorType::sampled);
			}
			for(auto& t: textures_) {
				texture_allocator_->free(t);
				t = {};
			}
		} else {
			for(auto& a: allocations_) {
				a = allocator_->allocate(cfg_.bytes);
				if(!a.range.size) fail("HeapAllocator::allocate");
			}
			for(auto& a: allocations_) allocator_->free(a);
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		auto data = create_destroy::pattern(cfg_);
		std::vector<uint8_t> bytes((uint8_t*)data.data(), (uint8_t*)(data.data() + data.size()));
		if(cfg_.texture) {
			TexturePool pool(ctx_.device, 1);
			gpu::Texture* t = pool.create(desc_);
			ctx_.upload_texture(t, desc_, {&bytes, 1});
			auto out = ctx_.read_texture(t, cfg_.edge, cfg_.edge);
			return words_image(out.rgba.data(), out.rgba.size());
		}
		auto a = allocator_->allocate(cfg_.bytes);
		ctx_.upload({a.range.gpu, cfg_.bytes}, bytes.data(), cfg_.bytes);
		auto out = ctx_.read({a.range.gpu, cfg_.bytes});
		allocator_->free(a);
		return words_image(out.data(), out.size());
	}

private:
	Context& ctx_;
	create_destroy::Config cfg_;
	gpu::TextureDesc desc_{};
	uint32_t slot_ = 0;
	gpu::GpuHeap heap_{};
	gpu::TextureHeap texture_heap_{};
	std::unique_ptr<gpu::HeapAllocator> allocator_;
	std::unique_ptr<gpu::TextureAllocator> texture_allocator_;
	std::vector<gpu::HeapAllocation<gpu::byte>> allocations_;
	std::vector<gpu::PlacedTexture> textures_;
};

class Transfer final : public Test {
public:
	static constexpr uint64_t kDirectUploadMax = 64ull << 20;

	Transfer(Context& ctx, const Params& params) : ctx_(ctx), cfg_(transfer::parse(params)), host_(transfer::pattern(cfg_)), gpu_(ctx.device, gpu::MemoryType::gpu_only, 1) {
		auto r = gpu_.allocate(cfg_.bytes);
		device_ = {r.gpu, cfg_.bytes};
		if(cfg_.upload && cfg_.bytes > kDirectUploadMax) {
			uploads_ = std::make_unique<gpu::UploadQueue>(ctx_.device, kDirectUploadMax);
			if(!uploads_->valid()) fail("UploadQueue");
		} else if(cfg_.upload) {
			staging_ = gpu::create_gpu_heap(ctx_.device, cfg_.bytes, gpu::MemoryType::cpu_visible);
			if(!staging_.owner) fail("create_gpu_heap (staging)");
			pool_ = check(gpu::create_command_pool(ctx_.device), "create_command_pool");
		} else {
			ctx_.upload(device_, host_.data(), cfg_.bytes);
			staging_ = gpu::create_gpu_heap(ctx_.device, cfg_.bytes, gpu::MemoryType::readback);
			if(!staging_.owner) fail("create_gpu_heap (readback)");
			pool_ = check(gpu::create_command_pool(ctx_.device), "create_command_pool");
			std::fill(host_.begin(), host_.end(), 0u);
		}
		check_errors("transfer setup");
	}

	~Transfer() override {
		ctx_.finish();
		if(uploads_) uploads_->destroy();
		if(pool_) gpu::destroy_command_pool(pool_);
		if(staging_.owner) gpu::destroy_gpu_heap(staging_);
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		if(uploads_) {
			uploads_->upload_buffer(device_, {host_.data(), cfg_.bytes});
			uploads_->wait();
		} else if(cfg_.upload) {
			std::memcpy(staging_.range.cpu, host_.data(), cfg_.bytes);
			gpu::reset_command_pool(pool_);
			gpu::CommandBuffer* c = check(gpu::begin_commands(pool_), "begin_commands");
			gpu::copy_memory(c, {staging_.range.gpu, cfg_.bytes}, device_);
			gpu::barrier(c, gpu::Stage::transfer, gpu::Access::transfer_write, gpu::Stage::all_commands,
				gpu::Access::transfer_read | gpu::Access::shader_read);
			gpu::end_commands(c);
			ctx_.wait(ctx_.submit(c));
		} else {
			gpu::reset_command_pool(pool_);
			gpu::CommandBuffer* c = check(gpu::begin_commands(pool_), "begin_commands");
			gpu::copy_memory(c, device_, {staging_.range.gpu, cfg_.bytes});
			gpu::barrier(c, gpu::Stage::transfer, gpu::Access::transfer_write, gpu::Stage::host, gpu::Access::host_read);
			gpu::end_commands(c);
			ctx_.wait(ctx_.submit(c));
			std::memcpy(host_.data(), staging_.range.cpu, cfg_.bytes);
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		if(!cfg_.upload) return words_image(host_.data(), cfg_.bytes);
		auto out = ctx_.read(device_);
		return words_image(out.data(), out.size());
	}

private:
	Context& ctx_;
	transfer::Config cfg_;
	std::vector<uint32_t> host_;
	HeapPool gpu_;
	gpu::GpuRange device_{};
	std::unique_ptr<gpu::UploadQueue> uploads_;
	gpu::GpuHeap staging_{};
	gpu::CommandPool* pool_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_create_destroy(Context& ctx, const Params& params) {
	return std::make_unique<CreateDestroy>(ctx, params);
}

std::unique_ptr<Test> create_transfer(Context& ctx, const Params& params) {
	return std::make_unique<Transfer>(ctx, params);
}

}  // namespace nab::nga
