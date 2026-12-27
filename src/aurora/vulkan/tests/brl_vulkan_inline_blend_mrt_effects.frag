#version 450
/* Two blended targets, a late depth write, and memory writes inside control
 * flow before them: the shape of a vkd3d-proton pixel shader with UAV writes
 * and SV_Depth into two render targets. */
layout(location = 0) in vec4 colour;
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
layout(set = 0, binding = 0, r32ui) uniform writeonly uimage2D marks;
layout(set = 0, binding = 1) buffer Counter { uint hits; };
layout(push_constant) uniform Push { uint iterations; };
void main()
{
   ivec2 px = ivec2(gl_FragCoord.xy);
   float acc = 0.0;
   for (uint i = 0u; i < iterations + uint(px.x & 3); i++)
      acc += 0.0625;
   if ((px.x & 1) == 0) {
      imageStore(marks, px, uvec4(uint(px.y * 64 + px.x) + 1u));
      memoryBarrierImage();
      atomicAdd(hits, 1u);
   }
   gl_FragDepth = colour.x * 0.5 + 0.25;
   out0 = vec4(colour.xy, acc * 0.25, 0.5) * 0.5;
   out1 = vec4(acc * 0.125, colour.yx, 0.25) * 0.25;
}
