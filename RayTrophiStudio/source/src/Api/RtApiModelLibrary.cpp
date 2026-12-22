#include "Api/RtApiModelLibrary.h"

#include "AssetRegistry.h"
#include "ModelGen/ModelGen.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <tuple>

namespace rtapi {
namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

fs::path libraryRoot() {
    const auto root = AssetRegistry::resolveDefaultRoot();
    return root.empty() ? fs::path() : fs::path(root) / "models";
}

Result fail(json& out, const char* field, const std::string& message, const std::string& hint = {}) {
    out = {{"field", field}};
    if (!hint.empty()) out["hint"] = hint;
    return Result::fail(message);
}

bool text(const json& request, const char* key, std::string& value, json& out, Result& bad) {
    const auto it = request.find(key);
    if (it == request.end() || it->is_null()) return true;
    if (!it->is_string()) return bad = fail(out, key, std::string(key) + ": expected text"), false;
    value = it->get<std::string>();
    return true;
}

// Lower case, with Turkish letters written as their plain neighbours, so "kopru" finds "köprü".
std::string fold(const std::string& s) {
    static const std::pair<const char*, char> letters[] = {
        {"\xC3\xA7", 'c'}, {"\xC3\x87", 'c'}, {"\xC4\x9F", 'g'}, {"\xC4\x9E", 'g'}, {"\xC4\xB1", 'i'}, {"\xC4\xB0", 'i'},
        {"\xC3\xB6", 'o'}, {"\xC3\x96", 'o'}, {"\xC5\x9F", 's'}, {"\xC5\x9E", 's'}, {"\xC3\xBC", 'u'}, {"\xC3\x9C", 'u'}};
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        const auto it = std::find_if(std::begin(letters), std::end(letters), [&](const auto& l) { return s.compare(i, 2, l.first) == 0; });
        if (it != std::end(letters)) out += it->second, ++i;
        else out += s[i] >= 'A' && s[i] <= 'Z' ? char(s[i] + 32) : s[i];
    }
    return out;
}

std::string known(const std::vector<ModelLibraryItem>& items) {
    std::string all;
    for (const auto& i : items) all += (all.empty() ? "" : ", ") + i.id;
    return all;
}

json settings(const ModelGen::Header& header) {
    json out = json::object();
    for (const ModelGen::Parameter& p : header.parameters) {
        json& row = out[p.name] = {{"label", p.label}, {"value", p.value}, {"min", p.min}, {"max", p.max}};
        if (p.whole) row["int"] = true;
    }
    return out;
}

} // namespace

unsigned long long modelLibraryStamp() {
    unsigned long long stamp = 1469598103934665603ull;
    std::error_code ec;
    for (fs::recursive_directory_iterator file(libraryRoot(), ec), end; !ec && file != end; file.increment(ec)) {
        std::error_code inner;
        if (file->path().extension() != ".model") continue;
        const auto when = (unsigned long long)file->last_write_time(inner).time_since_epoch().count();
        stamp += (when ^ (unsigned long long)fs::hash_value(file->path())) * 1099511628211ull; // any order gives the same sum
    }
    return stamp;
}

std::vector<ModelLibraryItem> modelLibraryScan(std::vector<std::string>& rejected) {
    std::vector<ModelLibraryItem> items;
    rejected.clear();
    std::error_code ec;
    for (fs::directory_iterator folder(libraryRoot(), ec), end; !ec && folder != end; folder.increment(ec)) {
        std::error_code inner;
        if (!folder->is_directory(inner)) continue;
        for (fs::directory_iterator file(folder->path(), inner); !inner && file != end; file.increment(inner)) {
            if (file->path().extension() != ".model") continue;
            const std::u8string stem = file->path().stem().u8string(), group = folder->path().filename().u8string();
            ModelLibraryItem item;
            item.id.assign(stem.begin(), stem.end());
            item.category.assign(group.begin(), group.end());
            std::ifstream in(file->path(), std::ios::binary);
            item.source.assign(std::istreambuf_iterator<char>(in), {});
            ModelGen::Header header;
            ModelGen::Error error;
            if (!ModelGen::readHeader(item.source, header, error)) {
                rejected.push_back(item.id + ": line " + std::to_string(error.line) + ": " + error.message);
                continue;
            }
            item.title = header.title.empty() ? item.id : header.title;
            item.about = header.about;
            item.tags = header.tags;
            item.unit = header.unit;
            items.push_back(std::move(item));
        }
    }
    // Building blocks first, then things made of them, the user's own models last. A new folder
    // needs no entry here; it stands before My Models.
    const auto rank = [](const std::string& c) {
        static const char* const order[] = {"basic", "profiles", "parts", "mechanical", "architecture", "interior", "exterior", "decor", "equipment", "weapons", "nature"};
        return c == kUserModelCategory ? 100 : int(std::find(std::begin(order), std::end(order), c) - std::begin(order));
    };
    std::sort(items.begin(), items.end(), [&](const auto& a, const auto& b) {
        return std::make_tuple(rank(a.category), a.category, a.title, a.id) < std::make_tuple(rank(b.category), b.category, b.title, b.id);
    });
    return items;
}

bool modelLibraryMatches(const ModelLibraryItem& item, const std::string& search) {
    const std::string all = fold(item.id + " " + item.title + " " + item.about + " " + item.tags + " " + item.category);
    std::istringstream words(fold(search));
    for (std::string w; words >> w;)
        if (all.find(w) == std::string::npos) return false;
    return true;
}

Result modelLibrary(const json& request, json& out) {
    out = json::object();
    std::string search, category, model;
    Result bad = Result::success();
    if (!text(request, "search", search, out, bad) || !text(request, "category", category, out, bad) || !text(request, "model", model, out, bad)) return bad;
    std::vector<std::string> rejected;
    const auto items = modelLibraryScan(rejected);
    if (!model.empty()) {
        const auto it = std::find_if(items.begin(), items.end(), [&](const auto& i) { return i.id == model; });
        if (it == items.end()) return fail(out, "model", "no library model named \"" + model + "\"", known(items));
        json set;
        if (const Result r = modelParameters(it->source, set); !r.ok) return r;
        out = {{"model", it->id}, {"title", it->title}, {"about", it->about}, {"category", it->category}, {"unit", it->unit}, {"set", std::move(set)}};
        return Result::success();
    }
    json groups = json::object();
    size_t count = 0;
    for (const auto& i : items) {
        if ((!category.empty() && i.category != category) || !modelLibraryMatches(i, search)) continue;
        groups[i.category][i.id] = i.about.empty() ? i.title : i.about;
        ++count;
    }
    out = {{"count", count}, {"models", std::move(groups)}};
    if (!rejected.empty()) out["rejected"] = rejected;
    return Result::success();
}

Result modelParameters(const std::string& source, json& out) {
    ModelGen::Header header;
    ModelGen::Error error;
    if (!ModelGen::readHeader(source, header, error)) return Result::fail(error.message);
    out = settings(header);
    return Result::success();
}

Result modelLibraryDraft(const json& request, ModelDraft& draft, json& out) {
    out = json::object();
    std::string model, name;
    Result bad = Result::success();
    if (!text(request, "model", model, out, bad) || !text(request, "name", name, out, bad)) return bad;
    std::vector<std::string> rejected;
    const auto items = modelLibraryScan(rejected);
    const auto it = std::find_if(items.begin(), items.end(), [&](const auto& i) { return i.id == model; });
    if (it == items.end()) return fail(out, "model", "no library model named \"" + model + "\"", known(items));
    draft.source = it->source;
    const auto set = request.find("set");
    if (const Result r = modelSetParameters(set == request.end() ? json() : *set, false, draft, out); !r.ok) return r;
    if (name.empty()) return Result::success();
    ModelGen::Error error;
    if (!ModelGen::renameModel(draft.source, name, draft.source, error)) return fail(out, "name", error.message, error.hint);
    return Result::success();
}

Result modelLibrarySave(const json& request, const std::string& source, json& out) {
    out = json::object();
    std::string id, title, about;
    Result bad = Result::success();
    if (!text(request, "id", id, out, bad) || !text(request, "title", title, out, bad) || !text(request, "about", about, out, bad)) return bad;
    const auto over = request.find("overwrite");
    const bool overwrite = over != request.end() && over->is_boolean() && over->get<bool>();
    // The id becomes a file name and a model name.
    if (id.empty() || id.size() > 64 || id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos || (id[0] >= '0' && id[0] <= '9'))
        return fail(out, "id", "id: expected up to 64 of a-z, 0-9 and _, not starting with a digit");
    // Windows opens a device instead of a file under these names, whatever the extension.
    const bool port = id.size() == 4 && (id.rfind("com", 0) == 0 || id.rfind("lpt", 0) == 0) && id[3] >= '0' && id[3] <= '9';
    if (port || id == "con" || id == "prn" || id == "aux" || id == "nul") return fail(out, "id", "id: \"" + id + "\" is reserved by Windows");
    std::vector<std::string> rejected;
    for (const auto& i : modelLibraryScan(rejected))
        if (i.id == id && (i.category != kUserModelCategory || !overwrite))
            return fail(out, "id", "the library already has \"" + id + "\"", i.category == kUserModelCategory ? "pass overwrite=true to replace it" : "choose another id");
    std::string body;
    ModelGen::Error error;
    ModelGen::Header header;
    if (!ModelGen::renameModel(source, id, body, error) || !ModelGen::readHeader(body, header, error)) return Result::fail(error.message);
    const auto line = [](std::string s) {
        std::replace_if(s.begin(), s.end(), [](unsigned char c) { return c < 32; }, ' ');
        return s;
    };
    const auto replace = [&](const char* key, const std::string& value) {
        std::istringstream in(body);
        std::string rest;
        for (std::string l; std::getline(in, l);)
            if (l.rfind(key, 0) != 0) rest += l + "\n";
        body = std::string(key) + " " + line(value) + "\n" + rest;
    };
    if (!about.empty()) replace("# about:", about);
    if (!title.empty() || header.title.empty()) replace("# title:", title.empty() ? id : title);

    const fs::path root = libraryRoot();
    if (root.empty()) return Result::fail("the assets folder was not found");
    const fs::path folder = root / kUserModelCategory;
    std::error_code ec;
    fs::create_directories(folder, ec);
    // Written beside the target first, so a failed write cannot damage a saved model.
    const fs::path target = folder / (id + ".model"), part = folder / (id + ".part");
    std::ofstream file(part, std::ios::binary | std::ios::trunc);
    file << body;
    file.close();
    if (!file) return fs::remove(part, ec), Result::fail("the model file could not be written");
    fs::rename(part, target, ec);
    if (ec) {
        const std::string why = ec.message();
        fs::remove(part, ec);
        return Result::fail("the model file could not be written: " + why);
    }
    out = {{"model", id}, {"category", kUserModelCategory}};
    return Result::success();
}

} // namespace rtapi
