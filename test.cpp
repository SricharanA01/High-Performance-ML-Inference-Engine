#include "engine.hpp"
#include <cassert>
#include <iostream>
int main(){Dense d;std::vector<float>x(128,1);auto expected=d.predict(x);assert(expected.size()==32);float ref=0;for(int k=0;k<128;++k)ref+=float(k%31-15)/100;assert(std::abs(expected[0]-std::max(0.f,ref))<1e-5);Batcher b;std::vector<std::future<std::vector<float>>> fs;for(int i=0;i<100;++i)fs.push_back(b.submit(x));for(auto& f:fs)assert(f.get()==expected);bool bad=false;try{b.submit({1});}catch(const std::invalid_argument&){bad=true;}assert(bad);auto f=b.submit(x);b.shutdown();assert(f.get()==expected);bad=false;try{b.submit(x);}catch(const std::runtime_error&){bad=true;}assert(bad);std::cout<<"Inference tests passed\n";}
