#include "RtIpcModelGen.h"

#include "Api/RtApiModelGen.h"
#include "Api/RtApiModelLibrary.h"

#include <initializer_list>
#include <memory>
#include <sstream>
#include <string>
#include <utility>

namespace {

using json = nlohmann::json;
using Draft = std::shared_ptr<rtapi::ModelDraft>;

json failed(const std::string& message, const json& detail) {
    json out = detail.is_object() ? detail : json::object();
    // The transport forwards the message, code and field only, so everything a caller needs to
    // repair the text goes into the message.
    std::string text = out.contains("line") ? "line " + out["line"].dump() + ": " + message : message;
    if (out.contains("hint") && out["hint"].is_string()) text += " | " + out["hint"].get<std::string>();
    out["__error"] = text;
    out["code"] = out.contains("field") ? "invalid_parameter" : out.contains("line") ? "invalid_model" : "model_failed";
    return out;
}

// Empty when missing or not text.
std::string readText(const json& params, const char* key) {
    return params.contains(key) && params[key].is_string() ? params[key].get<std::string>() : std::string();
}
bool readFlag(const json& params, const char* key) {
    return params.contains(key) && params[key].is_boolean() && params[key].get<bool>();
}

// False, with the reply filled in, when the request has a key the method does not know. A misspelled
// key would otherwise be ignored and look like a setting that has no effect.
bool fields(const json& params, std::initializer_list<const char*> known, json& reply) {
    for (const auto& item : params.items()) {
        bool found = false;
        std::string all;
        for (const char* k : known) {
            found |= item.key() == k;
            all += (all.empty() ? "" : ", ") + std::string(k);
        }
        if (found) continue;
        reply = failed("unknown parameter \"" + item.key() + "\"", {{"field", item.key()}, {"hint", all}});
        return false;
    }
    return true;
}

// Reads the text of a model in the scene, on the main thread.
json find(const std::string& name, bool latest, const Draft& draft, const RtIpcModelGenEnqueue& enqueue) {
    return enqueue([name, latest, draft](UIContext&) {
        json out;
        const rtapi::Result r = rtapi::modelFind(name, latest, out, *draft);
        return r.ok ? out : failed(r.error, out);
    });
}

json compileAndCommit(const json& request, bool commit, const Draft& draft, const RtIpcModelGenEnqueue& enqueue) {
    json out;
    const rtapi::Result built = rtapi::modelCompile(request, out, *draft);
    if (!built.ok) return failed(built.error, out);
    if (!commit) return out;
    return enqueue([request, draft, out](UIContext&) {
        json result = out;
        const rtapi::Result r = rtapi::modelCommit(request, *draft, result);
        return r.ok ? result : failed(r.error, result);
    });
}

} // namespace

bool dispatchModelGenIpc(const std::string& method, const json& params, const RtIpcModelGenEnqueue& enqueue, json& output) {
    if (method.rfind("model.", 0) != 0) return false;
    const Draft draft = std::make_shared<rtapi::ModelDraft>();
    if (method == "model.help") {
        if (!fields(params, {"topic"}, output)) return true;
        const rtapi::Result r = rtapi::modelHelp(readText(params, "topic"), output);
        if (!r.ok) output = failed(r.error, output);
        return true;
    }
    if (method == "model.build") {
        if (!fields(params, {"source", "quality", "position", "dry_run", "view", "size", "path", "overwrite"}, output)) return true;
        const bool dry = readFlag(params, "dry_run");
        json request(params);
        output = compileAndCommit(request, !dry, draft, enqueue);
        return true;
    }
    if (method == "model.library") {
        if (!fields(params, {"search", "category", "model"}, output)) return true;
        const rtapi::Result r = rtapi::modelLibrary(params, output);
        if (!r.ok) output = failed(r.error, output);
        return true;
    }
    if (method == "model.add") {
        if (!fields(params, {"model", "set", "name", "quality", "position", "dry_run", "view", "size", "path"}, output)) return true;
        json notes;
        const rtapi::Result r = rtapi::modelLibraryDraft(params, *draft, notes);
        if (!r.ok) {
            output = failed(r.error, notes);
            return true;
        }
        json request(params);
        request["source"] = draft->source;
        request["add"] = true;
        output = compileAndCommit(request, !readFlag(params, "dry_run"), draft, enqueue);
        if (notes.contains("adjusted") && !output.contains("__error")) output["adjusted"] = notes["adjusted"];
        return true;
    }
    if (method == "model.set") {
        if (!fields(params, {"name", "set", "quality", "dry_run", "view", "size", "path", "overwrite"}, output)) return true;
        const json found = find(readText(params, "name"), readFlag(params, "overwrite"), draft, enqueue);
        if (found.contains("__error")) {
            output = found;
            return true;
        }
        json notes = json::object();
        const rtapi::Result r = rtapi::modelSetParameters(params.contains("set") ? params["set"] : json(), false, *draft, notes);
        if (!r.ok) {
            output = failed(r.error, notes);
            return true;
        }
        json request(params);
        request["source"] = draft->source;
        if (!request.contains("quality") || request["quality"].is_null()) request["quality"] = found["quality"];
        output = compileAndCommit(request, !readFlag(params, "dry_run"), draft, enqueue);
        if (notes.contains("adjusted") && !output.contains("__error")) output["adjusted"] = notes["adjusted"];
        return true;
    }
    if (method == "model.save") {
        if (!fields(params, {"name", "id", "title", "about", "overwrite"}, output)) return true;
        const json found = find(readText(params, "name"), false, draft, enqueue);
        if (found.contains("__error")) {
            output = found;
            return true;
        }
        const rtapi::Result r = rtapi::modelLibrarySave(params, draft->source, output);
        if (!r.ok) output = failed(r.error, output);
        return true;
    }
    if (method == "model.patch") {
        const std::string name = readText(params, "name");
        if (!fields(params, {"name", "lines", "quality", "dry_run", "view", "size", "path", "overwrite"}, output)) return true;
        const std::string lines = readText(params, "lines");
        if (name.empty() || lines.empty()) {
            output = failed("name and lines are needed", {{"field", name.empty() ? "name" : "lines"}});
            return true;
        }
        json found = find(name, readFlag(params, "overwrite"), draft, enqueue);
        if (found.contains("__error")) {
            output = std::move(found);
            return true;
        }
        json detail = json::object();
        const rtapi::Result patched = rtapi::modelPatch(lines, *draft, detail);
        if (!patched.ok) {
            output = failed(patched.error, detail);
            return true;
        }
        json request(params);
        request["source"] = draft->source;
        if (!request.contains("quality") || request["quality"].is_null()) request["quality"] = found["quality"];
        // Renaming would leave the old object behind under its old name.
        output = compileAndCommit(request, false, draft, enqueue);
        if (output.contains("__error")) {
            // The line number belongs to the merged text, which the caller has not seen.
            if (output.contains("line") && output["line"].is_number_integer()) {
                std::istringstream text(draft->source);
                std::string line;
                for (int i = output["line"].get<int>(); i > 0 && std::getline(text, line); --i) {}
                output["__error"] = output["__error"].get<std::string>() + " | in: " + line;
            }
            return true;
        }
        if (output["name"] != found["model"]) {
            output = failed("a patch cannot rename the model; use model.build for a new name", json::object());
            return true;
        }
        if (!readFlag(params, "dry_run")) {
            output = enqueue([request, draft, out = output](UIContext&) {
                json result = out;
                const rtapi::Result r = rtapi::modelCommit(request, *draft, result);
                return r.ok ? result : failed(r.error, result);
            });
        }
        return true;
    }
    if (method == "model.inspect") {
        if (!fields(params, {"name", "part", "source"}, output)) return true;
        const std::string name = readText(params, "name"), part = readText(params, "part");
        if (name.empty()) {
            output = enqueue([](UIContext&) {
                json out;
                const rtapi::Result r = rtapi::modelList(out);
                return r.ok ? out : failed(r.error, out);
            });
            return true;
        }
        const json found = find(name, false, draft, enqueue);
        output = found.contains("__error") ? found : compileAndCommit(found, false, draft, enqueue);
        if (output.contains("__error")) return true;
        json detail;
        const rtapi::Result r = rtapi::modelInspect(*draft, part, detail);
        output = r.ok ? detail : failed(r.error, detail);
        if (!r.ok) return true;
        if (part.empty()) {
            output["quality"] = found["quality"];
            json set;
            if (rtapi::modelParameters(draft->source, set).ok && !set.empty()) output["set"] = std::move(set);
        }
        if (readFlag(params, "source")) output["source"] = found["source"];
        return true;
    }
    if (method == "model.view") {
        if (!fields(params, {"name", "views", "size", "path"}, output)) return true;
        json request = find(readText(params, "name"), false, draft, enqueue);
        output = request;
        if (request.contains("__error")) return true;
        request["view"] = params.contains("views") && !params["views"].is_null() ? params["views"] : json(true);
        if (params.contains("size")) request["size"] = params["size"];
        if (params.contains("path")) request["path"] = params["path"];
        const json built = compileAndCommit(request, false, draft, enqueue);
        output = built.contains("__error") ? built : json{{"view", built["view"]}, {"colors", built["colors"]}};
        return true;
    }
    return false;
}
