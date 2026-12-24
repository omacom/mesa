#version 450
#extension GL_EXT_demote_to_helper_invocation : require
/* Two blended targets after control flow and two demotes: the shape of a
 * vkd3d-proton pixel shader with alpha-tested discards into two render
 * targets. Both kills and the final coverage update land in the reconverged
 * tail, ahead of the colour transaction. */
layout(location = 0) in vec4 colour;
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
layout(push_constant) uniform Push { uint iterations; };
void main()
{
   ivec2 px = ivec2(gl_FragCoord.xy);
   float acc = 0.0;
   for (uint i = 0u; i < iterations + uint(px.x & 3); i++)
      acc += 0.0625;
   if ((px.y & 3) == 1)
      demote;
   if ((px.x & 7) == 2)
      demote;
   out0 = vec4(colour.xy, acc * 0.25, 0.5) * 0.5;
   out1 = vec4(acc * 0.125, colour.yx, 0.25) * 0.25;
}
