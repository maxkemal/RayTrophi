#pragma once
// Private short-coat frame transport. Orthogonal polar factor of the
// 2-D tangent-plane deformation B * inverse(A), without an inverse or SVD.
#include <algorithm>
#include <cmath>
namespace Hair::GuideFrame {
struct Edges2 { float ux, uy, vx, vy; };  // two projected triangle edges
inline bool twist(Edges2 a, Edges2 b, float& c, float& s) {
    c = 1.f; s = 0.f;
    const float da = a.ux*a.vy-a.vx*a.uy, db = b.ux*b.vy-b.vx*b.uy;
    const float aa = a.ux*a.ux+a.uy*a.uy+a.vx*a.vx+a.vy*a.vy;
    const float bb = b.ux*b.ux+b.uy*b.uy+b.vx*b.vx+b.vy*b.vy;
    // Collapsed or mirrored projected triangles do not define a unique
    // physically useful proper twist. Preserve the existing frame there.
    if (!(std::abs(da)>1e-6f*aa && std::abs(db)>1e-6f*bb) || ((da<0)!=(db<0))) return false;
    const float u = b.ux*a.vy-b.vx*a.uy-b.uy*a.vx+b.vy*a.ux;
    const float v = b.uy*a.vy-b.vy*a.uy+b.ux*a.vx-b.vx*a.ux;
    const float len = std::sqrt(u*u+v*v);
    if (!(len>0.f) || !std::isfinite(len)) return false;
    const float k = (da<0.f?-1.f:1.f)/len;
    c = u*k; s = v*k; return true;
}
}  // namespace Hair::GuideFrame

