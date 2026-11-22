import noapi;
import drawcalls_common;

[shader("fragment")]
float4 fragmentMain(DrawcallsVaryings v) : SV_Target {
	return drawcallsUnpackColor(v.color);
}
