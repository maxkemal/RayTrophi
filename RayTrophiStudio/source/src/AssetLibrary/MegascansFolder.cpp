#include "AssetLibrary/MegascansFolder.h"

#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <system_error>
#include <unordered_set>

namespace fs = std::filesystem;

namespace AssetLibrary
{
    namespace
    {
        std::string toLowerAscii(std::string_view text)
        {
            std::string out;
            out.reserve(text.size());
            for (const char ch : text)
            {
                out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
            }
            return out;
        }

        std::string trimAscii(std::string_view text)
        {
            std::size_t begin = 0;
            while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])))
            {
                ++begin;
            }
            std::size_t end = text.size();
            while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])))
            {
                --end;
            }
            return std::string(text.substr(begin, end - begin));
        }

        bool iequalsAscii(std::string_view a, std::string_view b)
        {
            if (a.size() != b.size())
            {
                return false;
            }
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                if (std::tolower(static_cast<unsigned char>(a[i])) !=
                    std::tolower(static_cast<unsigned char>(b[i])))
                {
                    return false;
                }
            }
            return true;
        }

        bool icontainsAscii(std::string_view haystack, std::string_view needle)
        {
            if (needle.empty())
            {
                return true;
            }
            if (haystack.size() < needle.size())
            {
                return false;
            }
            const std::string h = toLowerAscii(haystack);
            const std::string n = toLowerAscii(needle);
            return h.find(n) != std::string::npos;
        }

        std::string pathToUtf8(const fs::path& p)
        {
            const std::u8string u8 = p.generic_u8string();
            return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
        }

        fs::path utf8ToPath(const std::string& s)
        {
            return fs::path(
                reinterpret_cast<const char8_t*>(s.data()),
                reinterpret_cast<const char8_t*>(s.data() + s.size()));
        }

        double unitScaleToMetres(std::string_view unitRaw)
        {
            const std::string u = toLowerAscii(trimAscii(unitRaw));
            if (u == "mm")
            {
                return 0.001;
            }
            if (u == "cm")
            {
                return 0.01;
            }
            if (u == "km")
            {
                return 1000.0;
            }
            return 1.0;
        }

        bool parseDimensionNumber(const std::string& raw, double& outMetres, std::string* outUnit = nullptr)
        {
            const std::string trimmed = trimAscii(raw);
            if (trimmed.empty())
            {
                return false;
            }

            double val = 0.0;
            const char* first = trimmed.data();
            const char* last = first + trimmed.size();
            const auto [ptr, ec] = std::from_chars(first, last, val);
            if (ec != std::errc() || ptr == first || !std::isfinite(val) || val <= 0.0)
            {
                return false;
            }

            const std::string suffix =
                trimAscii(std::string_view(ptr, static_cast<std::size_t>(last - ptr)));
            if (outUnit != nullptr)
            {
                *outUnit = suffix;
            }
            if (!suffix.empty())
            {
                const std::string sLow = toLowerAscii(suffix);
                if (sLow != "m" && sLow != "cm" && sLow != "mm" && sLow != "km")
                {
                    return false;
                }
            }

            outMetres = val * unitScaleToMetres(suffix);
            return true;
        }

        bool parseDimensionJson(const nlohmann::json& val, double& outMetres)
        {
            if (val.is_number())
            {
                const double v = val.get<double>();
                if (std::isfinite(v) && v > 0.0)
                {
                    outMetres = v;
                    return true;
                }
                return false;
            }
            if (val.is_string())
            {
                return parseDimensionNumber(val.get<std::string>(), outMetres);
            }
            return false;
        }

        int parseMultiAxisDimensions(const std::string& raw, double& a, double& b, double& c)
        {
            std::string normalized = trimAscii(raw);
            if (normalized.empty())
            {
                return 0;
            }

            std::vector<std::string> parts;
            std::string current;
            for (const char ch : normalized)
            {
                if (ch == 'x' || ch == 'X' || ch == '*')
                {
                    parts.push_back(trimAscii(current));
                    current.clear();
                }
                else
                {
                    current.push_back(ch);
                }
            }
            parts.push_back(trimAscii(current));

            if (parts.size() < 2 || parts.size() > 3)
            {
                return 0;
            }

            std::vector<double> values(parts.size(), 0.0);
            std::vector<std::string> units(parts.size());
            std::string trailingUnit;

            for (std::size_t i = 0; i < parts.size(); ++i)
            {
                if (!parseDimensionNumber(parts[i], values[i], &units[i]))
                {
                    return 0;
                }
                if (!units[i].empty())
                {
                    trailingUnit = units[i];
                }
            }

            // If only the final token carried a unit (e.g., "2x2 m" or "120x50x200 cm"),
            // apply that unit to preceding tokens that had no explicit unit.
            if (!trailingUnit.empty())
            {
                const double scale = unitScaleToMetres(trailingUnit);
                for (std::size_t i = 0; i < parts.size(); ++i)
                {
                    if (units[i].empty())
                    {
                        values[i] *= scale;
                    }
                }
            }

            a = values[0];
            b = values[1];
            if (parts.size() == 3)
            {
                c = values[2];
                return 3;
            }
            return 2;
        }

        void extractDimensions(
            const nlohmann::json& doc,
            double& lengthM,
            double& widthM,
            double& heightM)
        {
            double dimArrLen = 0.0;
            double dimArrWid = 0.0;
            double dimArrHgt = 0.0;
            double scanLen = 0.0;
            double scanWid = 0.0;

            if (doc.contains("meta") && doc["meta"].is_array())
            {
                for (const auto& entry : doc["meta"])
                {
                    if (!entry.is_object())
                    {
                        continue;
                    }
                    if (!entry.contains("key") || !entry["key"].is_string() || !entry.contains("value"))
                    {
                        continue;
                    }

                    const std::string key = toLowerAscii(entry["key"].get<std::string>());
                    const auto& val = entry["value"];

                    if (key == "length")
                    {
                        parseDimensionJson(val, lengthM);
                    }
                    else if (key == "width")
                    {
                        parseDimensionJson(val, widthM);
                    }
                    else if (key == "height")
                    {
                        parseDimensionJson(val, heightM);
                    }
                    else if (key == "scanarea" && val.is_string())
                    {
                        double dummy = 0.0;
                        if (parseMultiAxisDimensions(val.get<std::string>(), scanLen, scanWid, dummy) < 2)
                        {
                            scanLen = 0.0;
                            scanWid = 0.0;
                        }
                    }
                    else if (key == "dimensions" && val.is_array() && !val.empty())
                    {
                        const nlohmann::json* chosen = nullptr;
                        for (const auto& item : val)
                        {
                            if (!item.is_object())
                            {
                                continue;
                            }
                            if (chosen == nullptr)
                            {
                                chosen = &item;
                            }
                            if (item.contains("variation") && item["variation"].is_number_integer() &&
                                item["variation"].get<int>() == 1)
                            {
                                chosen = &item;
                                break;
                            }
                        }
                        if (chosen != nullptr)
                        {
                            if (chosen->contains("length"))
                            {
                                parseDimensionJson((*chosen)["length"], dimArrLen);
                            }
                            if (chosen->contains("width"))
                            {
                                parseDimensionJson((*chosen)["width"], dimArrWid);
                            }
                            if (chosen->contains("height"))
                            {
                                parseDimensionJson((*chosen)["height"], dimArrHgt);
                            }
                        }
                    }
                }
            }

            if (lengthM <= 0.0 && dimArrLen > 0.0)
            {
                lengthM = dimArrLen;
            }
            if (widthM <= 0.0 && dimArrWid > 0.0)
            {
                widthM = dimArrWid;
            }
            if (heightM <= 0.0 && dimArrHgt > 0.0)
            {
                heightM = dimArrHgt;
            }

            if (lengthM <= 0.0 && scanLen > 0.0)
            {
                lengthM = scanLen;
            }
            if (widthM <= 0.0 && scanWid > 0.0)
            {
                widthM = scanWid;
            }

            if (doc.contains("physicalSize"))
            {
                const auto& phys = doc["physicalSize"];
                if (phys.is_string())
                {
                    double pa = 0.0;
                    double pb = 0.0;
                    double pc = 0.0;
                    const int count = parseMultiAxisDimensions(phys.get<std::string>(), pa, pb, pc);
                    if (count == 3)
                    {
                        if (lengthM <= 0.0)
                        {
                            lengthM = pa;
                        }
                        if (widthM <= 0.0)
                        {
                            widthM = pb;
                        }
                        if (heightM <= 0.0)
                        {
                            heightM = pc;
                        }
                    }
                    else if (count == 2)
                    {
                        // Real Megascans 3D assets often put a placeholder "1x1" in physicalSize
                        // while real metres live in meta. Only fall back to 2D physicalSize if
                        // neither length nor width came from meta.
                        if (lengthM <= 0.0 && widthM <= 0.0)
                        {
                            lengthM = pa;
                            widthM = pb;
                        }
                    }
                }
                else if (phys.is_object())
                {
                    if (lengthM <= 0.0)
                    {
                        if (phys.contains("length"))
                        {
                            parseDimensionJson(phys["length"], lengthM);
                        }
                        else if (phys.contains("x"))
                        {
                            parseDimensionJson(phys["x"], lengthM);
                        }
                    }
                    if (widthM <= 0.0)
                    {
                        if (phys.contains("width"))
                        {
                            parseDimensionJson(phys["width"], widthM);
                        }
                        else if (phys.contains("y"))
                        {
                            parseDimensionJson(phys["y"], widthM);
                        }
                    }
                    if (heightM <= 0.0)
                    {
                        if (phys.contains("height"))
                        {
                            parseDimensionJson(phys["height"], heightM);
                        }
                        else if (phys.contains("z"))
                        {
                            parseDimensionJson(phys["z"], heightM);
                        }
                    }
                }
                else if (phys.is_array())
                {
                    if (phys.size() >= 1 && lengthM <= 0.0)
                    {
                        parseDimensionJson(phys[0], lengthM);
                    }
                    if (phys.size() >= 2 && widthM <= 0.0)
                    {
                        parseDimensionJson(phys[1], widthM);
                    }
                    if (phys.size() >= 3 && heightM <= 0.0)
                    {
                        parseDimensionJson(phys[2], heightM);
                    }
                }
            }
        }

        void extractStringArray(const nlohmann::json& doc, const char* key, std::vector<std::string>& out)
        {
            if (!doc.contains(key) || !doc[key].is_array())
            {
                return;
            }
            std::unordered_set<std::string> seen;
            for (const auto& item : doc[key])
            {
                if (!item.is_string())
                {
                    continue;
                }
                const std::string val = trimAscii(item.get<std::string>());
                if (val.empty())
                {
                    continue;
                }
                const std::string low = toLowerAscii(val);
                if (seen.insert(low).second)
                {
                    out.push_back(val);
                }
            }
        }

        bool isImageExtension(std::string_view extLow)
        {
            return extLow == ".png" || extLow == ".jpg" || extLow == ".jpeg" ||
                extLow == ".tga" || extLow == ".tif" || extLow == ".tiff" || extLow == ".exr";
        }

        std::vector<std::string> tokenizeStem(std::string_view stem)
        {
            std::vector<std::string> tokens;
            std::string cur;
            for (const char ch : stem)
            {
                if (ch == '_' || ch == '-' || ch == ' ')
                {
                    if (!cur.empty())
                    {
                        tokens.push_back(toLowerAscii(cur));
                        cur.clear();
                    }
                }
                else
                {
                    cur.push_back(ch);
                }
            }
            if (!cur.empty())
            {
                tokens.push_back(toLowerAscii(cur));
            }
            return tokens;
        }

        int extractLodIndex(const fs::path& p)
        {
            const std::vector<std::string> tokens = tokenizeStem(pathToUtf8(p.stem()));
            for (const std::string& tok : tokens)
            {
                if (tok.size() == 4 && tok.rfind("lod", 0) == 0 &&
                    std::isdigit(static_cast<unsigned char>(tok[3])))
                {
                    return tok[3] - '0';
                }
            }
            return -1;
        }

        std::vector<AssetLod> collectLods(const std::vector<fs::path>& candidates)
        {
            std::map<int, std::string> byIndex;
            for (const fs::path& cand : candidates)
            {
                const int lod = extractLodIndex(cand);
                if (lod < 0 || lod > 9)
                {
                    continue;
                }
                const std::string utf8 = pathToUtf8(cand);
                auto it = byIndex.find(lod);
                if (it == byIndex.end() || toLowerAscii(utf8) < toLowerAscii(it->second))
                {
                    byIndex[lod] = utf8;
                }
            }
            std::vector<AssetLod> out;
            out.reserve(byIndex.size());
            for (auto& [lod, path] : byIndex)
            {
                out.push_back({"LOD" + std::to_string(lod), std::move(path)});
            }
            return out;
        }

        int scoreFbxCandidate(const fs::path& p)
        {
            const std::string stemLow = toLowerAscii(pathToUtf8(p.stem()));
            if (stemLow.find("_lod0") != std::string::npos || stemLow == "lod0")
            {
                return 1000;
            }
            for (int lod = 1; lod <= 9; ++lod)
            {
                const std::string token = "_lod" + std::to_string(lod);
                if (stemLow.find(token) != std::string::npos)
                {
                    return 900 - lod * 10;
                }
            }
            if (stemLow.find("_high") != std::string::npos)
            {
                return 500;
            }
            return 100;
        }

        std::string selectBestFbx(const std::vector<fs::path>& candidates)
        {
            if (candidates.empty())
            {
                return {};
            }
            const fs::path* best = nullptr;
            int bestScore = -1;
            std::string bestPathLow;

            for (const fs::path& cand : candidates)
            {
                const int s = scoreFbxCandidate(cand);
                const std::string pLow = toLowerAscii(pathToUtf8(cand));
                if (best == nullptr || s > bestScore || (s == bestScore && pLow < bestPathLow))
                {
                    best = &cand;
                    bestScore = s;
                    bestPathLow = pLow;
                }
            }
            return best != nullptr ? pathToUtf8(*best) : std::string{};
        }

        std::vector<fs::path> listDirectFilesWithExt(const fs::path& dir, std::string_view extLow)
        {
            std::vector<fs::path> files;
            std::error_code ec;
            for (const auto& entry : fs::directory_iterator(dir, ec))
            {
                if (ec)
                {
                    break;
                }
                if (!entry.is_regular_file(ec))
                {
                    continue;
                }
                const std::string e = toLowerAscii(pathToUtf8(entry.path().extension()));
                if (e == extLow)
                {
                    files.push_back(entry.path());
                }
            }
            std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
                return toLowerAscii(pathToUtf8(a)) < toLowerAscii(pathToUtf8(b));
            });
            return files;
        }

        bool parseVarFolderIndex(const std::string& folderName, int& outIndex)
        {
            if (folderName.size() < 4)
            {
                return false;
            }
            if (toLowerAscii(folderName.substr(0, 3)) != "var")
            {
                return false;
            }
            int idx = 0;
            for (std::size_t i = 3; i < folderName.size(); ++i)
            {
                const unsigned char ch = static_cast<unsigned char>(folderName[i]);
                if (!std::isdigit(ch))
                {
                    return false;
                }
                idx = idx * 10 + (ch - '0');
            }
            outIndex = idx;
            return true;
        }

        std::string resolvePreview(const fs::path& pkgDir)
        {
            std::error_code ec;
            std::vector<fs::path> rootImages;
            for (const auto& entry : fs::directory_iterator(pkgDir, ec))
            {
                if (ec || !entry.is_regular_file(ec))
                {
                    continue;
                }
                const std::string extLow = toLowerAscii(pathToUtf8(entry.path().extension()));
                if (extLow == ".png" || extLow == ".jpg" || extLow == ".jpeg")
                {
                    rootImages.push_back(entry.path());
                }
            }
            std::sort(rootImages.begin(), rootImages.end(), [](const fs::path& a, const fs::path& b) {
                return toLowerAscii(pathToUtf8(a)) < toLowerAscii(pathToUtf8(b));
            });

            for (const fs::path& img : rootImages)
            {
                const std::string stemLow = toLowerAscii(pathToUtf8(img.stem()));
                if (stemLow.ends_with("_preview") || stemLow == "preview")
                {
                    return pathToUtf8(img);
                }
            }
            for (const fs::path& img : rootImages)
            {
                const std::string extLow = toLowerAscii(pathToUtf8(img.extension()));
                if (extLow == ".png")
                {
                    return pathToUtf8(img);
                }
            }

            const fs::path previewsDir = pkgDir / "previews";
            if (fs::exists(previewsDir, ec) && fs::is_directory(previewsDir, ec))
            {
                std::vector<fs::path> previewSub;
                for (const auto& entry : fs::directory_iterator(previewsDir, ec))
                {
                    if (ec || !entry.is_regular_file(ec))
                    {
                        continue;
                    }
                    const std::string extLow = toLowerAscii(pathToUtf8(entry.path().extension()));
                    if (extLow == ".png" || extLow == ".jpg" || extLow == ".jpeg")
                    {
                        previewSub.push_back(entry.path());
                    }
                }
                std::sort(previewSub.begin(), previewSub.end(), [](const fs::path& a, const fs::path& b) {
                    return toLowerAscii(pathToUtf8(a)) < toLowerAscii(pathToUtf8(b));
                });
                if (!previewSub.empty())
                {
                    return pathToUtf8(previewSub.front());
                }
            }

            return {};
        }

        enum class TextureSlot
        {
            None,
            Albedo,
            Normal,
            Roughness,
            Ao,
            Displacement,
            Opacity
        };

        struct ScoredTexture
        {
            int score = -1;
            std::string path;
        };

        struct TierScoredTextures
        {
            ScoredTexture albedo;
            ScoredTexture normal;
            ScoredTexture roughness;
            ScoredTexture ao;
            ScoredTexture displacement;
            ScoredTexture opacity;

            bool empty() const
            {
                return albedo.path.empty() && normal.path.empty() &&
                    roughness.path.empty() && ao.path.empty() &&
                    displacement.path.empty() && opacity.path.empty();
            }

            AssetTextures toTextures() const
            {
                AssetTextures t;
                t.albedo = albedo.path;
                t.normal = normal.path;
                t.roughness = roughness.path;
                t.ao = ao.path;
                t.displacement = displacement.path;
                t.opacity = opacity.path;
                return t;
            }
        };

        void updateSlotBest(
            TextureSlot slot,
            int totalScore,
            const std::string& utf8,
            TierScoredTextures& target)
        {
            auto updateBest = [&](ScoredTexture& st) {
                if (totalScore > st.score ||
                    (totalScore == st.score && toLowerAscii(utf8) < toLowerAscii(st.path)))
                {
                    st.score = totalScore;
                    st.path = utf8;
                }
            };
            switch (slot)
            {
                case TextureSlot::Albedo: updateBest(target.albedo); break;
                case TextureSlot::Normal: updateBest(target.normal); break;
                case TextureSlot::Roughness: updateBest(target.roughness); break;
                case TextureSlot::Ao: updateBest(target.ao); break;
                case TextureSlot::Displacement: updateBest(target.displacement); break;
                case TextureSlot::Opacity: updateBest(target.opacity); break;
                case TextureSlot::None: break;
            }
        }

        void considerTextureFile(
            const fs::path& filePath,
            int locationBonus,
            TierScoredTextures& overall,
            std::map<int, TierScoredTextures>& byResRank)
        {
            const std::string extLow = toLowerAscii(pathToUtf8(filePath.extension()));
            if (!isImageExtension(extLow))
            {
                return;
            }

            const std::string stem = pathToUtf8(filePath.stem());
            const std::vector<std::string> tokens = tokenizeStem(stem);
            if (tokens.empty())
            {
                return;
            }

            for (const std::string& tok : tokens)
            {
                if (tok == "preview" || tok == "thumb" || tok == "billboard")
                {
                    return;
                }
            }

            TextureSlot slot = TextureSlot::None;
            int resScore = 5;
            int resRank = 0;
            int lodScore = 50;

            for (const std::string& tok : tokens)
            {
                if (tok == "albedo" || tok == "basecolor" || tok == "diffuse")
                {
                    slot = TextureSlot::Albedo;
                }
                else if (tok == "normal" || tok == "normalbump")
                {
                    slot = TextureSlot::Normal;
                }
                else if (tok == "roughness")
                {
                    slot = TextureSlot::Roughness;
                }
                else if (tok == "ao" || tok == "ambientocclusion")
                {
                    slot = TextureSlot::Ao;
                }
                else if (tok == "displacement" || tok == "height")
                {
                    slot = TextureSlot::Displacement;
                }
                else if (tok == "opacity" || tok == "alpha")
                {
                    slot = TextureSlot::Opacity;
                }
                else if (tok == "16k")
                {
                    resScore = std::max(resScore, 160);
                    resRank = std::max(resRank, 16);
                }
                else if (tok == "8k")
                {
                    resScore = std::max(resScore, 80);
                    resRank = std::max(resRank, 8);
                }
                else if (tok == "4k")
                {
                    resScore = std::max(resScore, 40);
                    resRank = std::max(resRank, 4);
                }
                else if (tok == "2k")
                {
                    resScore = std::max(resScore, 20);
                    resRank = std::max(resRank, 2);
                }
                else if (tok == "1k")
                {
                    resScore = std::max(resScore, 10);
                    resRank = std::max(resRank, 1);
                }
                else if (tok.size() == 4 && tok.rfind("lod", 0) == 0 &&
                    std::isdigit(static_cast<unsigned char>(tok[3])))
                {
                    const int lodNum = tok[3] - '0';
                    lodScore = std::min(lodScore, 50 - lodNum * 5);
                }
            }

            if (slot == TextureSlot::None)
            {
                return;
            }

            const int extScore = (extLow == ".exr") ? 5 : 20;
            const int totalScore = locationBonus + resScore + lodScore + extScore;
            const std::string utf8 = pathToUtf8(filePath);

            updateSlotBest(slot, totalScore, utf8, overall);
            if (resRank > 0)
            {
                updateSlotBest(slot, totalScore, utf8, byResRank[resRank]);
            }
        }

        void resolveTexturesAndTiers(
            const fs::path& pkgDir,
            AssetTextures& outBest,
            std::vector<AssetTextureTier>& outTiers)
        {
            TierScoredTextures overall;
            std::map<int, TierScoredTextures> byResRank;

            auto scanDir = [&](const fs::path& dir, int locationBonus) {
                std::error_code ec;
                if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec))
                {
                    return;
                }
                for (const auto& entry : fs::directory_iterator(dir, ec))
                {
                    if (ec || !entry.is_regular_file(ec))
                    {
                        continue;
                    }
                    considerTextureFile(entry.path(), locationBonus, overall, byResRank);
                }
            };

            scanDir(pkgDir, 100);
            scanDir(pkgDir / "Textures" / "Atlas", 100);
            scanDir(pkgDir / "Textures", 50);

            outBest = overall.toTextures();
            outTiers.clear();
            for (auto it = byResRank.rbegin(); it != byResRank.rend(); ++it)
            {
                if (it->second.empty())
                {
                    continue;
                }
                AssetTextureTier tier;
                tier.resolution = std::to_string(it->first) + "K";
                tier.textures = it->second.toTextures();
                outTiers.push_back(std::move(tier));
            }
        }

        std::uint64_t computePackageBytes(const fs::path& pkgDir)
        {
            std::uint64_t total = 0;
            std::error_code ec;
            for (const auto& entry : fs::recursive_directory_iterator(pkgDir, ec))
            {
                if (ec)
                {
                    break;
                }
                if (entry.is_regular_file(ec))
                {
                    const auto sz = entry.file_size(ec);
                    if (!ec)
                    {
                        total += static_cast<std::uint64_t>(sz);
                    }
                }
            }
            return total;
        }

        struct ParsedMetadata
        {
            bool valid = false;
            std::string errorReason;
            nlohmann::json doc;
        };

        ParsedMetadata loadPackageMetadata(const fs::path& pkgDir)
        {
            const std::vector<fs::path> jsonFiles = listDirectFilesWithExt(pkgDir, ".json");
            if (jsonFiles.empty())
            {
                return {false, "missing metadata json", {}};
            }

            const std::string folderLow = toLowerAscii(pathToUtf8(pkgDir.filename()));
            std::vector<fs::path> ordered = jsonFiles;
            std::stable_sort(ordered.begin(), ordered.end(), [&](const fs::path& a, const fs::path& b) {
                const std::string stemA = toLowerAscii(pathToUtf8(a.stem()));
                const std::string stemB = toLowerAscii(pathToUtf8(b.stem()));
                const bool matchA = (folderLow == stemA || folderLow.ends_with("_" + stemA));
                const bool matchB = (folderLow == stemB || folderLow.ends_with("_" + stemB));
                if (matchA != matchB)
                {
                    return matchA;
                }
                return stemA < stemB;
            });

            std::string lastError;
            for (const fs::path& jf : ordered)
            {
                std::ifstream in(jf, std::ios::binary);
                if (!in.is_open())
                {
                    lastError = "cannot open json file";
                    continue;
                }

                std::ostringstream ss;
                ss << in.rdbuf();
                const std::string content = ss.str();

                nlohmann::json doc = nlohmann::json::parse(content, nullptr, false);
                if (doc.is_discarded())
                {
                    lastError = "malformed json: " + pathToUtf8(jf.filename());
                    continue;
                }
                if (!doc.is_object())
                {
                    lastError = "json root is not an object: " + pathToUtf8(jf.filename());
                    continue;
                }
                if (!doc.contains("id") || !doc["id"].is_string() ||
                    trimAscii(doc["id"].get<std::string>()).empty())
                {
                    lastError = "missing string field 'id' in " + pathToUtf8(jf.filename());
                    continue;
                }
                if (!doc.contains("name") || !doc["name"].is_string() ||
                    trimAscii(doc["name"].get<std::string>()).empty())
                {
                    lastError = "missing string field 'name' in " + pathToUtf8(jf.filename());
                    continue;
                }

                return {true, {}, std::move(doc)};
            }

            if (lastError.empty())
            {
                lastError = "no valid Megascans metadata json found";
            }
            return {false, lastError, {}};
        }

        std::vector<AssetVariant> discoverPlantVariants(
            const fs::path& pkgDir,
            const std::string& fallbackPreview)
        {
            struct VarDir
            {
                int index = 0;
                std::string name;
                fs::path path;
            };

            std::vector<VarDir> varDirs;
            std::error_code ec;
            for (const auto& entry : fs::directory_iterator(pkgDir, ec))
            {
                if (ec || !entry.is_directory(ec))
                {
                    continue;
                }
                const std::string dirName = pathToUtf8(entry.path().filename());
                int idx = 0;
                if (parseVarFolderIndex(dirName, idx))
                {
                    varDirs.push_back({idx, dirName, entry.path()});
                }
            }

            std::sort(varDirs.begin(), varDirs.end(), [](const VarDir& a, const VarDir& b) {
                if (a.index != b.index)
                {
                    return a.index < b.index;
                }
                return toLowerAscii(a.name) < toLowerAscii(b.name);
            });

            std::vector<AssetVariant> variants;
            for (const VarDir& vd : varDirs)
            {
                const std::vector<fs::path> fbxs = listDirectFilesWithExt(vd.path, ".fbx");
                const std::string modelPath = selectBestFbx(fbxs);
                if (modelPath.empty())
                {
                    continue;
                }

                std::string varPreview = resolvePreview(vd.path);
                if (varPreview.empty())
                {
                    varPreview = fallbackPreview;
                }

                AssetVariant v;
                v.id = vd.name;
                v.modelPath = modelPath;
                v.previewPath = std::move(varPreview);
                v.lods = collectLods(fbxs);
                variants.push_back(std::move(v));
            }
            return variants;
        }

        bool matchesSearchText(const AssetRecord& rec, const std::string& queryText)
        {
            if (queryText.empty())
            {
                return true;
            }
            if (icontainsAscii(rec.id, queryText) ||
                icontainsAscii(rec.title, queryText) ||
                icontainsAscii(rec.category, queryText))
            {
                return true;
            }
            for (const std::string& tag : rec.tags)
            {
                if (icontainsAscii(tag, queryText))
                {
                    return true;
                }
            }
            for (const std::string& cat : rec.categories)
            {
                if (icontainsAscii(cat, queryText))
                {
                    return true;
                }
            }
            return false;
        }

        bool matchesCategory(const AssetRecord& rec, const std::string& categoryFilter)
        {
            if (categoryFilter.empty())
            {
                return true;
            }
            if (iequalsAscii(rec.category, categoryFilter))
            {
                return true;
            }
            for (const std::string& cat : rec.categories)
            {
                if (iequalsAscii(cat, categoryFilter))
                {
                    return true;
                }
            }
            return false;
        }
    } // namespace

    MegascansFolder::MegascansFolder()
        : m_snapshot(std::make_shared<const Snapshot>())
    {
    }

    MegascansFolder::MegascansFolder(MegascansFolder&& other) noexcept
    {
        std::scoped_lock lock(other.m_mutex);
        m_snapshot = std::move(other.m_snapshot);
        other.m_snapshot = std::make_shared<const Snapshot>();
    }

    MegascansFolder& MegascansFolder::operator=(MegascansFolder&& other) noexcept
    {
        if (this == &other)
        {
            return *this;
        }
        std::scoped_lock lock(m_mutex, other.m_mutex);
        m_snapshot = std::move(other.m_snapshot);
        other.m_snapshot = std::make_shared<const Snapshot>();
        return *this;
    }

    void MegascansFolder::clear()
    {
        auto empty = std::make_shared<const Snapshot>();
        std::scoped_lock lock(m_mutex);
        m_snapshot = std::move(empty);
    }

    bool MegascansFolder::scan(const std::string& rootDir, std::string& error)
    {
        error.clear();
        const fs::path rootPath = utf8ToPath(rootDir);
        std::error_code ec;
        if (rootDir.empty() || !fs::exists(rootPath, ec) || !fs::is_directory(rootPath, ec))
        {
            error = "Megascans root directory does not exist or is not a directory: " + rootDir;
            clear();
            return false;
        }

        auto next = std::make_shared<Snapshot>();
        next->rootDir = pathToUtf8(rootPath);

        static constexpr const char* kCategoryDirs[] = {"3d", "3dplant", "surface", "atlas"};
        std::unordered_set<std::string> seenIds;

        for (const char* catName : kCategoryDirs)
        {
            const fs::path catDir = rootPath / catName;
            if (!fs::exists(catDir, ec) || !fs::is_directory(catDir, ec))
            {
                continue;
            }

            std::vector<fs::path> pkgDirs;
            for (const auto& entry : fs::directory_iterator(catDir, ec))
            {
                if (ec)
                {
                    break;
                }
                if (entry.is_directory(ec))
                {
                    pkgDirs.push_back(entry.path());
                }
            }
            std::sort(pkgDirs.begin(), pkgDirs.end(), [](const fs::path& a, const fs::path& b) {
                return toLowerAscii(pathToUtf8(a.filename())) < toLowerAscii(pathToUtf8(b.filename()));
            });

            for (const fs::path& pkgDir : pkgDirs)
            {
                const std::string folderName = pathToUtf8(pkgDir.filename());
                ParsedMetadata meta = loadPackageMetadata(pkgDir);
                if (!meta.valid)
                {
                    next->rejected.push_back({folderName, meta.errorReason});
                    continue;
                }

                const std::string assetId = trimAscii(meta.doc["id"].get<std::string>());
                const std::string idLow = toLowerAscii(assetId);
                if (!seenIds.insert(idLow).second)
                {
                    next->rejected.push_back({folderName, "duplicate asset id: " + assetId});
                    continue;
                }

                AssetRecord rec;
                rec.source = "megascans";
                rec.id = assetId;
                rec.title = trimAscii(meta.doc["name"].get<std::string>());
                rec.category = catName;
                rec.license = "Quixel Megascans (Local)";
                rec.attribution = "Quixel Megascans";
                rec.local = true;
                rec.materialOnly = (std::string_view(catName) == "surface" ||
                    std::string_view(catName) == "atlas");

                extractStringArray(meta.doc, "tags", rec.tags);
                extractStringArray(meta.doc, "categories", rec.categories);
                extractDimensions(meta.doc, rec.lengthM, rec.widthM, rec.heightM);

                rec.previewPath = resolvePreview(pkgDir);
                resolveTexturesAndTiers(pkgDir, rec.textures, rec.textureTiers);
                rec.bytes = computePackageBytes(pkgDir);

                if (rec.materialOnly)
                {
                    rec.rootPath = pathToUtf8(pkgDir);
                }
                else if (std::string_view(catName) == "3dplant")
                {
                    rec.variants = discoverPlantVariants(pkgDir, rec.previewPath);
                    const std::vector<fs::path> rootFbxs = listDirectFilesWithExt(pkgDir, ".fbx");
                    rec.rootPath = selectBestFbx(rootFbxs);
                    rec.lods = collectLods(rootFbxs);
                    if (rec.rootPath.empty() && !rec.variants.empty())
                    {
                        rec.rootPath = rec.variants.front().modelPath;
                        rec.lods = rec.variants.front().lods;
                    }
                }
                else
                {
                    std::vector<fs::path> fbxs = listDirectFilesWithExt(pkgDir, ".fbx");
                    if (fbxs.empty())
                    {
                        // Some 3d assets place their mesh inside Var1/ instead of package root.
                        std::vector<AssetVariant> fallbackVars =
                            discoverPlantVariants(pkgDir, rec.previewPath);
                        if (!fallbackVars.empty())
                        {
                            rec.rootPath = fallbackVars.front().modelPath;
                            rec.lods = fallbackVars.front().lods;
                        }
                    }
                    else
                    {
                        rec.rootPath = selectBestFbx(fbxs);
                        rec.lods = collectLods(fbxs);
                    }
                }

                next->records.push_back(std::move(rec));
            }
        }

        std::sort(next->records.begin(), next->records.end(), [](const AssetRecord& a, const AssetRecord& b) {
            const std::string aLow = toLowerAscii(a.id);
            const std::string bLow = toLowerAscii(b.id);
            if (aLow != bLow)
            {
                return aLow < bLow;
            }
            return a.id < b.id;
        });

        next->idToIndex.reserve(next->records.size());
        for (std::size_t i = 0; i < next->records.size(); ++i)
        {
            next->idToIndex[toLowerAscii(next->records[i].id)] = i;
        }

        std::sort(next->rejected.begin(), next->rejected.end(), [](const RejectedAsset& a, const RejectedAsset& b) {
            return toLowerAscii(a.id) < toLowerAscii(b.id);
        });

        std::scoped_lock lock(m_mutex);
        m_snapshot = std::move(next);
        return true;
    }

    std::shared_ptr<const MegascansFolder::Snapshot> MegascansFolder::snapshot() const
    {
        std::scoped_lock lock(m_mutex);
        return m_snapshot;
    }

    std::string MegascansFolder::rootDir() const
    {
        return snapshot()->rootDir;
    }

    std::size_t MegascansFolder::count() const
    {
        return snapshot()->records.size();
    }

    std::string MegascansFolder::sourceId() const
    {
        return "megascans";
    }

    AssetSearchResult MegascansFolder::search(const AssetSearchQuery& query) const
    {
        const std::shared_ptr<const Snapshot> snap = snapshot();
        const std::string textFilter = trimAscii(query.text);
        const std::string catFilter = trimAscii(query.category);
        const std::size_t safeOffset = (query.offset > 0) ? static_cast<std::size_t>(query.offset) : 0;
        const std::size_t safeLimit = static_cast<std::size_t>(std::clamp(query.limit, 1, 200));

        std::vector<const AssetRecord*> matches;
        matches.reserve(snap->records.size());
        for (const AssetRecord& rec : snap->records)
        {
            if (matchesCategory(rec, catFilter) && matchesSearchText(rec, textFilter))
            {
                matches.push_back(&rec);
            }
        }

        AssetSearchResult result;
        result.total = matches.size();
        if (safeOffset >= matches.size())
        {
            return result;
        }

        const std::size_t endIdx = std::min(matches.size(), safeOffset + safeLimit);
        result.items.reserve(endIdx - safeOffset);
        for (std::size_t i = safeOffset; i < endIdx; ++i)
        {
            result.items.push_back(*matches[i]);
        }
        return result;
    }

    std::optional<AssetRecord> MegascansFolder::info(const std::string& id) const
    {
        const std::shared_ptr<const Snapshot> snap = snapshot();
        const auto it = snap->idToIndex.find(toLowerAscii(trimAscii(id)));
        if (it == snap->idToIndex.end())
        {
            return std::nullopt;
        }
        return snap->records[it->second];
    }

    std::vector<RejectedAsset> MegascansFolder::rejected() const
    {
        return snapshot()->rejected;
    }
}
