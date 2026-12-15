#pragma once
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <future>
#include <deque>
#include <chrono>
#include <stdexcept>
#include <algorithm>
#include <cmath>
// Deterministic CPU dense layer; no external runtime required.
class Dense {
 size_t in_,out_;std::vector<float> w,b;
public:
 Dense(size_t in=128,size_t out=32):in_(in),out_(out),w(in*out),b(out){if(!in||!out)throw std::invalid_argument("dimensions");for(size_t i=0;i<w.size();++i)w[i]=float(int(i%31)-15)/100;}
 size_t input_size()const{return in_;}
 std::vector<float> predict(const std::vector<float>& x)const{if(x.size()!=in_)throw std::invalid_argument("input dimension");std::vector<float> y(out_);for(size_t j=0;j<out_;++j){float s=b[j];for(size_t k=0;k<in_;++k)s+=x[k]*w[j*in_+k];y[j]=std::max(0.f,s);}return y;}
 std::vector<std::vector<float>> batch(const std::vector<std::vector<float>>& xs)const{std::vector<std::vector<float>> ys;ys.reserve(xs.size());for(auto& x:xs)ys.push_back(predict(x));return ys;}
};
class Batcher {
 struct Request{std::vector<float>x;std::promise<std::vector<float>>p;};
 Dense model;size_t cap,limit;std::chrono::microseconds delay;std::mutex m;std::condition_variable cv;std::deque<Request> q;bool stop=false;std::vector<std::thread> workers;
 void run(){for(;;){std::vector<Request> group;{std::unique_lock lock(m);cv.wait(lock,[&]{return stop||!q.empty();});if(stop&&q.empty())return;auto end=std::chrono::steady_clock::now()+delay;cv.wait_until(lock,end,[&]{return stop||q.size()>=cap;});while(!q.empty()&&group.size()<cap){group.push_back(std::move(q.front()));q.pop_front();}}try{std::vector<std::vector<float>> xs;for(auto& r:group)xs.push_back(std::move(r.x));auto ys=model.batch(xs);for(size_t i=0;i<group.size();++i)group[i].p.set_value(std::move(ys[i]));}catch(...){for(auto& r:group)r.p.set_exception(std::current_exception());}}}
public:
 Batcher(size_t batch=16,size_t threads=2,size_t max_queue=4096,std::chrono::microseconds wait=std::chrono::microseconds(100)):cap(batch),limit(max_queue),delay(wait){if(!batch||!threads||!max_queue)throw std::invalid_argument("configuration");try{for(size_t i=0;i<threads;++i)workers.emplace_back([this]{run();});}catch(...){shutdown();throw;}}
 std::future<std::vector<float>> submit(std::vector<float>x){if(x.size()!=model.input_size())throw std::invalid_argument("input dimension");Request r{std::move(x),{}};auto f=r.p.get_future();{std::lock_guard lock(m);if(stop||q.size()>=limit)throw std::runtime_error("queue unavailable");q.push_back(std::move(r));}cv.notify_all();return f;}
 void shutdown(){{std::lock_guard lock(m);stop=true;}cv.notify_all();for(auto& t:workers)if(t.joinable())t.join();}
 ~Batcher(){shutdown();}
};
