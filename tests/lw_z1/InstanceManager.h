#pragma once
struct InstanceManager {
    static InstanceManager& getInstance(){static InstanceManager m;return m;}
    bool updateScatterVisibility(const LiveWorld::ChangeLedger&,double,bool){return false;}
};
