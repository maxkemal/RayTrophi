#version 450
#include "hair_viewport_push.glsl"
layout(location=0) in vec3 inPosition;
layout(location=1) in float inCoord;
layout(location=2) in float inThickness;
layout(location=3) in vec3 inTransmission;
layout(location=0) out float vCoord;
layout(location=1) out float vThickness;
layout(location=2) out vec3 vTransmission;
void main(){
    gl_Position=vec4(inPosition,1.0);
    vCoord=inCoord;vThickness=inThickness;vTransmission=inTransmission;
}
