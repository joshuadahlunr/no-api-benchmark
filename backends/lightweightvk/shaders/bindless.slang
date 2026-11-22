// LightweightVK's bindless descriptor set as its GLSL prelude declares it: every sampled texture at
// set 0 binding 0, every sampler at binding 1, indexed by the handles' index().

module bindless;

[[vk::binding(0, 0)]] public Texture2D<float4> kTextures2D[];
[[vk::binding(1, 0)]] public SamplerState kSamplers[];
