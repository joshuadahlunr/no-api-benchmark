// NoGraphicsAPI binding_changes: the drawcalls scene with a pipeline and/or texture switch per draw.
// A texture is a slot in the texture descriptor heap, named in the draw's root, so a texture switch
// binds nothing: each draw's root (built once at setup) carries its object and texture slot.
// Pipelines are one shader specialized per index (the SPIR-V's specialization constant default set,
// since NoGraphicsAPI's PSO creation takes no specialization data), switched with bind_pso when the
// draw uses another one.

#include "tests.h"

#include <nab/tests/binding_changes.h>

#include <binding_changes_fsMain.h>
#include <binding_changes_vsMain.h>

#include <chrono>

namespace nab::nga {

namespace {

// Must match DrawRoot in shaders/binding_changes.slang
struct DrawRoot {
	const float* vertices;
	const drawcalls::Object* object;
	uint32_t texture;
	uint32_t sampler;
	uint32_t padding[2];
};
static_assert(sizeof(DrawRoot) == 32);

class BindingChanges final : public Test {
public:
	BindingChanges(Context& ctx, const Params& params)
		: ctx_(ctx), cfg_(binding_changes::parse(params)), frames_(ctx, true, true), gpu_(ctx.device, gpu::MemoryType::gpu_only), cpu_(ctx.device, gpu::MemoryType::cpu_visible) {
		const auto& g = cfg_.grid;
		auto vertices = drawcalls::make_vertices(g);
		auto indices = drawcalls::make_indices();
		auto objects = drawcalls::make_objects(g);

		const gpu::TextureDesc tex_desc{.extent = {binding_changes::kTextureSize, binding_changes::kTextureSize, 1}, .format = gpu::Format::rgba8_unorm,
			.usage = gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_destination};
		texture_slot_ = ctx_.texture_slots.allocate(cfg_.distinct);
		std::vector<gpu::Texture*> textures(cfg_.distinct);
		for(uint32_t t = 0; t < cfg_.distinct; ++t) {
			textures[t] = textures_.create(tex_desc);
			gpu::write_texture_descriptor(ctx_.texture_heap, texture_slot_ + t, textures[t], gpu::TextureDescriptorType::sampled);
		}
		target_ = textures_.create({.extent = {g.width, g.height, 1}, .format = gpu::Format::rgba8_unorm,
			.usage = gpu::TextureUsage::color_attachment | gpu::TextureUsage::transfer_source});
		view_ = check(gpu::create_render_view(target_), "create_render_view");
		ctx_.run([&](gpu::CommandBuffer* c) {
			for(auto* tex: textures) gpu::initialize_texture(c, tex);
			gpu::initialize_texture(c, target_);
		});

		gpu::GpuRange v{}, o{};
		{
			Uploader up(ctx_, 4ull << 20);
			auto add = [&](const void* data, uint64_t bytes) {
				auto r = gpu_.allocate(bytes);
				up.buffer({r.gpu, bytes}, data, bytes);
				return gpu::GpuRange{r.gpu, bytes};
			};
			v = add(vertices.data(), vertices.size() * sizeof(float));
			indices_ = add(indices.data(), indices.size() * sizeof(uint32_t));
			o = add(objects.data(), objects.size() * sizeof(drawcalls::Object));
			for(uint32_t t = 0; t < cfg_.distinct; ++t) {
				auto texels = binding_changes::make_texture(t);
				std::vector<uint8_t> bytes((uint8_t*)texels.data(), (uint8_t*)(texels.data() + texels.size()));
				up.texture(textures[t], tex_desc, {&bytes, 1});
			}
			up.finish();
		}

		sampler_slot_ = ctx_.sampler_slots.allocate();
		gpu::write_sampler_descriptor(ctx_.sampler_heap, sampler_slot_, {.min_filter = gpu::Filter::nearest, .mag_filter = gpu::Filter::nearest,
			.mip_filter = gpu::Filter::nearest, .address_u = gpu::AddressMode::clamp_to_edge, .address_v = gpu::AddressMode::clamp_to_edge,
			.address_w = gpu::AddressMode::clamp_to_edge});

		auto roots = cpu_.allocate(g.draws * sizeof(DrawRoot), 16);
		auto* r = reinterpret_cast<DrawRoot*>(roots.cpu);
		for(uint32_t i = 0; i < g.draws; ++i)
			r[i] = {static_cast<const float*>(v.gpu), static_cast<const drawcalls::Object*>(o.gpu) + i,
				texture_slot_ + binding_changes::texture_of(cfg_, i), sampler_slot_, {}};
		roots_ = reinterpret_cast<const DrawRoot*>(roots.gpu);

		const gpu::ColorTargetDesc color{.format = gpu::Format::rgba8_unorm};
		for(uint32_t p = 0; p < cfg_.distinct; ++p) {
			auto fs = specialize(NAB_SPIRV(binding_changes_fsMain), p);
			pipelines_.push_back(check(gpu::create_graphics_pso(ctx_.device, {
				.vertex = stage(NAB_SPIRV(binding_changes_vsMain), "vsMain"),
				.fragment = {.code = {reinterpret_cast<const gpu::byte*>(fs.data()), fs.size() * 4}, .entry_point = "fsMain"},
				.color_targets = {&color, 1},
			}), "create_graphics_pso"));
		}
		check_errors("binding_changes setup");
	}

	~BindingChanges() override {
		ctx_.finish();
		for(auto* p: pipelines_) gpu::destroy_pso(p);
		gpu::destroy_render_view(view_);
		ctx_.texture_slots.release(texture_slot_, cfg_.distinct);
		ctx_.sampler_slots.release(sampler_slot_);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		gpu::CommandBuffer* c = frames_.begin();
		gpu::barrier(c, gpu::Stage::color_output, gpu::Access::color_write, gpu::Stage::color_output, gpu::Access::color_write);
		const gpu::ColorAttachment color{.render_view = view_, .load = gpu::LoadOp::clear, .clear = {0, 0, 0, 0}};
		gpu::begin_render_pass(c, {.colors = {&color, 1}});
		uint32_t bound = UINT32_MAX;
		for(uint32_t i = 0; i < cfg_.grid.draws; ++i) {
			const uint32_t p = binding_changes::pipeline_of(cfg_, i);
			if(p != bound) {
				gpu::bind_pso(c, pipelines_[p]);
				bound = p;
			}
			gpu::draw_indexed(c, roots_ + i, indices_, gpu::IndexType::uint32, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw));
		}
		gpu::end_render_pass(c);
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override { return ctx_.read_texture(target_, cfg_.grid.width, cfg_.grid.height); }

private:
	Context& ctx_;
	binding_changes::Config cfg_;
	Frames frames_;
	HeapPool gpu_, cpu_;
	TexturePool textures_{ctx_.device, 64ull << 20};
	gpu::GpuRange indices_{};
	const DrawRoot* roots_ = nullptr;
	uint32_t texture_slot_ = 0, sampler_slot_ = 0;
	gpu::Texture* target_ = nullptr;
	gpu::RenderView* view_ = nullptr;
	std::vector<gpu::PSO*> pipelines_;
};

}  // namespace

std::unique_ptr<Test> create_binding_changes(Context& ctx, const Params& params) {
	return std::make_unique<BindingChanges>(ctx, params);
}

}  // namespace nab::nga
