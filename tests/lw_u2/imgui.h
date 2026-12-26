using ImGuiDataType=int;
enum{ImGuiDataType_Float,ImGuiDataType_S32,ImGuiDataType_U64,ImGuiSliderFlags_AlwaysClamp};
#include <cstring>
namespace ImGui{
inline void SeparatorText(const char*) {}
inline int g_texts = 0;
inline void Text(const char*,...){++g_texts;}
inline void TextWrappedCount(const char*,...){++g_texts;}
inline bool CollapsingHeader(const char*){return true;}
inline bool Combo(const char*,int*,const char* const[],int){return false;}
inline void TextWrapped(const char* format, ...) {
    if (std::strstr(format, "Density multiplier")) ++g_texts;
}
inline void SetNextItemWidth(float){}
inline void PushID(const char*){}
inline void PopID(){}
inline bool Checkbox(const char*,bool* b){*b=!*b;return true;}
inline bool InputScalar(const char*,int t,void* p){
 if(t==0)++*static_cast<float*>(p);else if(t==1)++*static_cast<int*>(p);else ++*static_cast<uint64_t*>(p);return true;
}
inline bool InputDouble(const char*,double* d,int,int,const char*){++*d;return true;}
inline bool SliderInt(const char*,int* i,int,int,const char*,int){++*i;return true;}
inline bool TreeNode(void*,const char*,...){return true;}
inline void TreePop(){}
inline void BeginDisabled(bool){}
inline void EndDisabled(){}
}
