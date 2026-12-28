#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <memory>
#include <time.h>
#include <vector>

// Validate the newest ROS pose packet supplied by the mc_rtc plugin.
class SmplLiveInput
{
#pragma pack(push, 1)
  struct Header
  {
    char magic[8]; uint64_t session, sequence; double sourceTime, received;
    uint32_t valid, vertices; char identity[64];
  };
#pragma pack(pop)
  std::string identity_;
  double lastPoll_ = -1, timeout_ = .5;
  std::shared_ptr<const std::vector<uint8_t>> lastPacket_;
  bool seen_ = false;
public:
  bool enabled = false, valid = false, havePose = false;
  uint64_t session = 0, sequence = 0, receivedFrames = 0, rejectedFrames = 0;
  uint32_t revision = 0, poseRevision = 0;
  uint64_t continuity = 0;
  double received = 0, poseReceived = 0, sourceTime = 0, previousPeriod = 0;
  std::vector<float> pose = std::vector<float>(99, 0);
  std::vector<float> vertices = std::vector<float>(6890*3, 0), previousVertices, previousPose;
  std::string error;

  static double now()
  {
    timespec time{}; clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec + time.tv_nsec * 1e-9;
  }
  void configure(const std::string & cache, bool smpl)
  {
    const char * topic = std::getenv("SMPL_NLF_ROS_TOPIC");
    if(!topic) return;
    if(!*topic) throw std::runtime_error("SMPL_NLF_ROS_TOPIC must be nonempty");
    if(!smpl) throw std::runtime_error("Live SMPL requires a version-2 SMPL cache");
    std::ifstream file(std::filesystem::path(cache).parent_path()/"live_identity.txt");
    file >> identity_;
    if(identity_.size() != 64) throw std::runtime_error("Missing live cache identity; initialize smpl_nlf.live first");
    if(const char * timeout = std::getenv("SMPL_LIVE_TIMEOUT_S"))
    {
      char * end = nullptr; timeout_ = std::strtod(timeout, &end);
      if(end == timeout || *end || !std::isfinite(timeout_) || timeout_ < .05 || timeout_ > 10)
        throw std::runtime_error("SMPL_LIVE_TIMEOUT_S must be in [0.05,10]");
    }
    enabled = true;
  }
  double timeout() const { return timeout_; }
  bool fresh() const
  {
    const double age = now() - received;
    return enabled && havePose && valid && age >= 0 && age <= timeout_;
  }
  bool poll(const std::shared_ptr<const std::vector<uint8_t>> & packet)
  {
    if(!enabled) return false;
    const double current = now();
    if(current-lastPoll_ < .01) return false;
    lastPoll_ = current;
    if(!packet || packet == lastPacket_) return false;
    lastPacket_ = packet;
    constexpr size_t payload = (99 + 6890*3)*sizeof(float);
    if(packet->size() != sizeof(Header) + payload)
    { error = "Invalid live packet length"; ++rejectedFrames; return false; }
    Header header{};
    std::vector<float> geometry(99 + 6890*3);
    std::memcpy(&header, packet->data(), sizeof(header));
    std::memcpy(geometry.data(), packet->data() + sizeof(header), payload);
    if(std::memcmp(header.magic,"SMPLLV1\0",8) || header.vertices != 6890 || header.valid > 1
       || std::string(header.identity,64) != identity_ || !std::isfinite(header.sourceTime)
       || header.sourceTime < 0 || !std::isfinite(header.received) || header.received <= 0 || header.received > current+.1)
    { error = "Invalid live packet contract or cache identity"; ++rejectedFrames; return false; }
    if(seen_ && header.session == session && (header.sequence <= sequence || header.received < received || header.sourceTime < sourceTime))
      return false;
    if(header.valid)
    {
      if(!std::all_of(geometry.begin(),geometry.end(),[](float v) { return std::isfinite(v); }))
      { error = "Nonfinite live geometry"; ++rejectedFrames; return false; }
      for(int joint = 0; joint < 24; ++joint)
      {
        double norm = 0;
        for(int k = 0; k < 4; ++k) norm += std::pow(geometry[3+4*joint+k],2);
        if(std::abs(norm-1) > .001)
        { error = "Invalid live joint quaternion"; ++rejectedFrames; return false; }
      }
    }
    const bool contiguous = havePose && valid && header.session == session && header.valid
        && header.sourceTime > sourceTime && header.received > received && header.received-received <= timeout_;
    if(!contiguous) ++continuity;
    previousVertices = contiguous ? vertices : std::vector<float>{};
    previousPose = contiguous ? pose : std::vector<float>{};
    previousPeriod = contiguous ? header.sourceTime-sourceTime : 0;
    if(header.valid)
    {
      std::copy(geometry.begin(),geometry.begin()+99,pose.begin());
      std::copy(geometry.begin()+99,geometry.end(),vertices.begin());
      poseReceived = header.received;
      havePose = true; ++poseRevision;
    }
    valid = header.valid; session = header.session; sequence = header.sequence;
    received = header.received; sourceTime = header.sourceTime;
    seen_ = true; ++revision; ++receivedFrames; error.clear();
    return true;
  }
};
