// NoGraphicsAPI drawcalls, the way its cube example draws: no vertex input (the vertex shader reads
// the vertices through a pointer in the root), an index buffer as a GpuRange, and a root pointer per
// draw. Data the GPU only reads lives in a gpu_only heap filled through the UploadQueue; roots the CPU
// writes live in a cpu_visible heap, written in place.
//   native        a root per draw, built once at setup, pointing at that draw's object
//   push          a root per draw written into this frame's bump allocator as the draw is recorded,
//                 the cube example's per-draw path and NoGraphicsAPI's stand-in for push constants
//   baseinstance  one root, the object index as firstInstance
//   indirect      one root, one draw_indexed_indirect for every draw

#include "tests.h"

#include <NoGraphicsAPIUtility/bump_allocator.hpp>

#include <nab/tests/drawcalls.h>

#include <drawcalls_fsMain.h>
#include <drawcalls_vsInstance.h>
#include <drawcalls_vsNative.h>

#include <chrono>
#include <memory>

namespace nab::nga {

namespace {

// Must match DrawRoot in shaders/drawcalls.slang
struct DrawRoot {
	const float* vertices;
	const drawcalls::Object* objects;
};
static_assert(sizeof(DrawRoot) == 16);

class Drawcalls final : public Test {
public:
	Drawcalls(Context& ctx, const Params& params)
		: ctx_(ctx), cfg_(drawcalls::parse(params)), frames_(ctx), gpu_(ctx.device, gpu::MemoryType::gpu_only), cpu_(ctx.device, gpu::MemoryType::cpu_visible) {
		if(cfg_.variant == "push") variant_ = Variant::Push;
		else if(cfg_.variant == "native") variant_ = Variant::Native;
		else if(cfg_.variant == "baseinstance") variant_ = Variant::BaseInstance;
		else variant_ = Variant::Indirect;

		auto vertices = drawcalls::make_vertices(cfg_);
		auto indices = drawcalls::make_indices();
		auto objects = drawcalls::make_objects(cfg_);
		{
			Uploader up(ctx_);
			auto add = [&](const void* data, uint64_t bytes) {
				auto r = gpu_.allocate(bytes);
				up.buffer({r.gpu, bytes}, data, bytes);
				return gpu::GpuRange{r.gpu, bytes};
			};
			vertices_ = add(vertices.data(), vertices.size() * sizeof(float));
			indices_ = add(indices.data(), indices.size() * sizeof(uint32_t));
			objects_ = add(objects.data(), objects.size() * sizeof(drawcalls::Object));
			if(variant_ == Variant::Indirect) {
				auto cmds = drawcalls::make_indirect(cfg_);
				args_ = add(cmds.data(), cmds.size() * sizeof(drawcalls::DrawIndexedIndirect));
			}
			up.finish();
		}
		const auto* v = static_cast<const float*>(vertices_.gpu);
		const auto* o = static_cast<const drawcalls::Object*>(objects_.gpu);

		const uint32_t n = cfg_.draws;
		switch(variant_) {
		case Variant::Native: {
			auto roots = cpu_.allocate(n * sizeof(DrawRoot), 16);
			auto* r = reinterpret_cast<DrawRoot*>(roots.cpu);
			for(uint32_t i = 0; i < n; ++i) r[i] = {v, o + i};
			roots_ = reinterpret_cast<const DrawRoot*>(roots.gpu);
			break;
		}
		case Variant::Push:
			for(auto& f: frame_roots_) f = cpu_.allocate(n * sizeof(DrawRoot), 16);
			break;
		case Variant::BaseInstance:
		case Variant::Indirect: {
			auto root = cpu_.allocate(sizeof(DrawRoot), 16);
			*reinterpret_cast<DrawRoot*>(root.cpu) = {v, o};
			roots_ = reinterpret_cast<const DrawRoot*>(root.gpu);
			break;
		}
		}

		target_ = textures_.create({.extent = {cfg_.width, cfg_.height, 1}, .format = gpu::Format::rgba8_unorm,
			.usage = gpu::TextureUsage::color_attachment | gpu::TextureUsage::transfer_source});
		view_ = check(gpu::create_render_view(target_), "create_render_view");
		ctx_.run([&](gpu::CommandBuffer* c) { gpu::initialize_texture(c, target_); });

		const bool instance = variant_ == Variant::BaseInstance || variant_ == Variant::Indirect;
		const gpu::ColorTargetDesc color{.format = gpu::Format::rgba8_unorm};
		pso_ = check(gpu::create_graphics_pso(ctx_.device, {
			.vertex = instance ? stage(NAB_SPIRV(drawcalls_vsInstance), "vsInstance") : stage(NAB_SPIRV(drawcalls_vsNative), "vsNative"),
			.fragment = stage(NAB_SPIRV(drawcalls_fsMain), "fsMain"),
			.color_targets = {&color, 1},
		}), "create_graphics_pso");
		check_errors("drawcalls setup");
	}

	~Drawcalls() override {
		ctx_.finish();
		gpu::destroy_pso(pso_);
		gpu::destroy_render_view(view_);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		gpu::CommandBuffer* c = frames_.begin();
		// The previous frame wrote the same target
		gpu::barrier(c, gpu::Stage::color_output, gpu::Access::color_write, gpu::Stage::color_output, gpu::Access::color_write);
		const gpu::ColorAttachment color{.render_view = view_, .load = gpu::LoadOp::clear, .clear = {0, 0, 0, 0}};  // drawcalls::kClearColor
		gpu::begin_render_pass(c, {.colors = {&color, 1}});
		gpu::bind_pso(c, pso_);

		const uint32_t n = cfg_.draws;
		const gpu::GpuRange indices = indices_;
		switch(variant_) {
		case Variant::Native:
			for(uint32_t i = 0; i < n; ++i)
				gpu::draw_indexed(c, roots_ + i, indices, gpu::IndexType::uint32, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw));
			break;
		case Variant::Push: {
			gpu::BumpAllocator roots(frame_roots_[frames_.slot()]);
			const auto* v = static_cast<const float*>(vertices_.gpu);
			const auto* o = static_cast<const drawcalls::Object*>(objects_.gpu);
			for(uint32_t i = 0; i < n; ++i) {
				const gpu::GpuCpuRange<DrawRoot> root = roots.allocate<DrawRoot>();
				*root.cpu = {v, o + i};
				gpu::draw_indexed(c, root.gpu, indices, gpu::IndexType::uint32, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw));
			}
			break;
		}
		case Variant::BaseInstance:
			for(uint32_t i = 0; i < n; ++i)
				gpu::draw_indexed(c, roots_, indices, gpu::IndexType::uint32, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), i);
			break;
		case Variant::Indirect:
			gpu::draw_indexed_indirect(c, roots_, indices, gpu::IndexType::uint32, args_, n, sizeof(drawcalls::DrawIndexedIndirect));
			break;
		}
		gpu::end_render_pass(c);
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override { return ctx_.read_texture(target_, cfg_.width, cfg_.height); }

private:
	enum class Variant { Native, Push, BaseInstance, Indirect };

	Context& ctx_;
	drawcalls::Config cfg_;
	Frames frames_;
	HeapPool gpu_, cpu_;
	TexturePool textures_{ctx_.device, 64ull << 20};
	Variant variant_ = Variant::Native;
	gpu::GpuRange vertices_{}, indices_{}, objects_{}, args_{};
	const DrawRoot* roots_ = nullptr;
	std::array<gpu::GpuCpuRange<gpu::byte>, Frames::kInFlight> frame_roots_{};
	gpu::Texture* target_ = nullptr;
	gpu::RenderView* view_ = nullptr;
	gpu::PSO* pso_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_drawcalls(Context& ctx, const Params& params) {
	return std::make_unique<Drawcalls>(ctx, params);
}

}  // namespace nab::nga
