// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../v2/inference.h"
#include <fstream>
#include <map>
#include <string>
#include <sstream>

namespace omega {
class PlayingSettings {
    std::map<std::string,std::string> packaged;
    std::map<std::string,double> effective;
    const char* get(const char* name) const{
        if(auto* value=std::getenv(name))return value;
        auto it=packaged.find(name);
        return it==packaged.end()?nullptr:it->second.c_str();
    }
public:
    explicit PlayingSettings(const fs::path& home){
        if(std::getenv("OMEGA_MANAGED_PROFILE"))return;
        const auto path=home/"apex_profile.cfg";
        if(!fs::exists(path))return;
        std::ifstream input(path);
        if(!input)throw std::runtime_error("cannot read packaged Omega settings");
        for(std::string line;std::getline(input,line);){
            if(!line.empty() && line.back()=='\r')line.pop_back();
            if(line.empty())continue;
            auto split=line.find('=');
            if(split==std::string::npos || !line.starts_with("OMEGA_") || split+1>=line.size() ||
               !packaged.emplace(line.substr(0,split),line.substr(split+1)).second)
                throw std::runtime_error("invalid packaged Omega setting");
        }
    }
    bool flag(const char* key,bool fallback){
        bool value=fallback;
        if(auto* v=get(key)){
            if(std::string_view(v)=="1")value=true;
            else if(std::string_view(v)=="0")value=false;
            else throw std::invalid_argument(std::string(key)+" requires 0 or 1");
        }
        effective.emplace(key,value);return value;
    }
    int integer(const char* key,int fallback,int lo,int hi){
        int value=fallback;
        if(auto* v=get(key))value=std::clamp(std::stoi(v),lo,hi);
        effective.emplace(key,value);return value;
    }
    double number(const char* key,double fallback,double lo,double hi){
        double value=fallback;
        if(auto* v=get(key)){
            double n=std::stod(v);
            if(!std::isfinite(n))throw std::invalid_argument(key);
            value=std::clamp(n,lo,hi);
        }
        effective.emplace(key,value);return value;
    }
    std::string describe() const{
        std::ostringstream result;
        result.precision(17);
        result<<"{\"packaged\":"<<(packaged.empty()?"false":"true")<<",\"values\":{";
        bool first=true;
        for(const auto& [key,num]:effective){
            if(!first)result<<',';
            result<<'"'<<key<<"\":"<<num;
            first=false;
        }
        result<<"}}";return result.str();
    }
};
}
