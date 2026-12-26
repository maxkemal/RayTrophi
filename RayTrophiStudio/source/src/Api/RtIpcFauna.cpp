#include "RtIpcFauna.h"
#include "Api/RtApiFauna.h"
#ifndef RT_PLAYER
#include "Api/RtApiFaunaAuthor.h"
#endif

using Json = nlohmann::json;

bool dispatchFaunaIpc(const std::string& method, const Json& params,
                      const RtIpcFaunaEnqueue& enqueue, Json& output) {
    using Read = rtapi::Result (*)(Json&);
    using Call = rtapi::Result (*)(const Json&, Json&);
    Read read = nullptr;
    Call call = nullptr;
    if (method == "fauna.species") read = rtapi::faunaSpecies;
    else if (method == "fauna.get") read = rtapi::faunaGet;
    else if (method == "fauna.status") read = rtapi::faunaStatus;
    else if (method == "fauna.set") call = rtapi::faunaSet;
    else if (method == "fauna.sample") call = rtapi::faunaSample;
    else if (method == "fauna.behavior.probe") call = rtapi::faunaBehaviorProbe;
    else if (method == "fauna.disturb") call = [](const Json& p, Json& out) {
        out = Json::object();
        return rtapi::faunaDisturb(p);
    };
    else if (method == "fauna.habitat_tag") call = rtapi::faunaHabitatTag;
    else if (method == "fauna.habitat_regions.get") read = rtapi::faunaHabitatRegionsGet;
    else if (method == "fauna.habitat_regions.set") call = rtapi::faunaHabitatRegionsSet;
    else if (method == "fauna.species_set") call = rtapi::faunaSpeciesSet;
    else if (method == "fauna.species_remove") call = rtapi::faunaSpeciesRemove;
    else if (method == "fauna.reload") call = rtapi::faunaReload;
#ifndef RT_PLAYER
    else if (method == "fauna.author.families") call = rtapi::faunaAuthorFamilies;
    else if (method == "fauna.author.build") call = rtapi::faunaAuthorBuild;
    else if (method == "fauna.author.preview") call = rtapi::faunaAuthorPreview;
    else if (method == "fauna.author.save") call = rtapi::faunaAuthorSave;
    else if (method == "fauna.author.export") call = rtapi::faunaAuthorExport;
    else if (method == "fauna.author.add_character") call = rtapi::faunaAuthorAddCharacter;
    else if (method == "fauna.author.add_editable") call = rtapi::faunaAuthorAddEditable;
    else if (method == "fauna.author.capture_edits") call = rtapi::faunaAuthorCaptureEdits;
    else if (method == "fauna.author.apply_edits") call = rtapi::faunaAuthorApplyEdits;
#endif
    else return false;

    output = enqueue([read, call, p = params.is_null() ? Json::object() : params](UIContext&) -> Json {
        Json out;
        if (read && (!p.is_object() || !p.empty()))
            return {{"code","fauna_failed"},{"__error", p.is_object() ? p.begin().key() + ": unknown field" : "params: expected object"}};
        auto r = read ? read(out) : call(p, out);
        if (!r.ok) return {{"code","fauna_failed"},{"__error",r.error}};
        return out;
    });
    return true;
}
