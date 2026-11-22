// The native path: every draw gets its own root pointer, the way no-api's samples draw meshes.
// no-api's direct draws always start at vertex 0, so SV_VertexID is the index within the quad.

import noapi;
import drawcalls_noapi;

[shader("vertex")]
DrawcallsVaryings vertexMain(uint vertex : SV_VertexID) {
	let root = *gpuVertexData<DrawRoot>();
	return drawcallsVertex(*root.objects, root.vertices[int(vertex)]);
}
