#pragma once
#include <mujoco/mujoco.h>
#include "SmplhDistanceWorker.h"
#include "SmplhContactForces.h"
#include "SmplLiveInput.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Native deterministic playback of smplh_cache.bin. The cache mapping is read-only;
// MuJoCo receives copied qpos and display vertices on the simulation thread.
class SmplhBridge
{
#pragma pack(push, 1)
  struct Header { char magic[8]; uint32_t frames, vertices, faces, regions, nq; double fps; };
#pragma pack(pop)
  int fd_ = -1, mesh_ = -1, surfaceGeom_ = -1;
  int surfaceBody_ = -1;
  void * mapping_ = MAP_FAILED;
  size_t bytes_ = 0;
  const float * qpos_ = nullptr;
  const float * vertices_ = nullptr;
  const uint32_t * faces_ = nullptr;
  uint32_t frameCount_ = 0, vertexCount_ = 0, faceCount_ = 0, frame_ = UINT32_MAX;
  double fps_ = 0;
  uint32_t nq_ = 211;
  SmplLiveInput live_;
  bool liveHoldForControl_ = false;
  double liveStatusTime_ = -1;
  double visualMaxSampleAge_ = 0.25;
  double simulationTime_ = 0;
  mjData * livePreviousData_ = nullptr;
  std::vector<mc_mujoco::SmplhRobotPose> liveHumanMotion_;
  bool smpl_ = false, stale_ = false, havePose_ = false;
  std::vector<double> timestamps_;
  std::vector<uint8_t> validity_;

  uint32_t recordedFrame(double elapsed) const
  {
    const double time = timestamps_.front() + elapsed;
    const auto after = std::upper_bound(timestamps_.begin(), timestamps_.end(), time);
    return after == timestamps_.begin() ? 0 : static_cast<uint32_t>(after - timestamps_.begin() - 1);
  }

  bool loop_ = false, dirty_ = false, initialized_ = false;
  int freezeFrame_ = -1;
  std::vector<int> joints_;
  std::vector<int> stationaryRobotJoints_;
  std::vector<mjtNum> stationaryRobotPose_;

  void holdStationaryRobot(const mjModel * m, mjData * d) const
  {
    for(size_t i = 0; i < stationaryRobotJoints_.size(); ++i)
    {
      const int joint = stationaryRobotJoints_[i];
      d->qpos[m->jnt_qposadr[joint]] = stationaryRobotPose_[i];
      d->qvel[m->jnt_dofadr[joint]] = 0;
    }
  }

  std::vector<std::string> regionNames_;
  std::vector<std::vector<uint32_t>> regionFaceIds_;
  mc_mujoco::SmplhDistanceWorker distanceWorker_;
  std::uint64_t sequence_ = 0;
  unsigned int steps_ = 0, distanceEvery_ = 25;
  bool distanceEnabled_ = true;
  std::string distanceGeometry_ = "mesh";
  bool distanceGeometryConfigured_ = false;
  bool contactsEnabled_ = true;
  mjData * contactData_ = nullptr;
  std::vector<std::pair<int, int>> contactBodies_; // target mocap id, skeleton body id
  std::vector<int> contactFreeJoints_;
  std::map<int, size_t> contactRegionByGeom_;
  std::map<std::string, int> contactGeomByRegion_;
  bool dynamicContacts_ = true;
  smplh_contact::Snapshot contactForces_;
  smplh_contact::Selection contactSelection_;
  std::array<double, 14> contactPeaks_{};
  std::ofstream contactCsv_;
  std::map<std::string, std::array<double, 2>> contactSizeScales_;
  std::map<std::string, std::array<double, 3>> contactOffsetSettings_;
  std::map<int, std::array<double, 3>> contactWorldOffsetsByBody_;
  std::vector<std::array<mjtNum, 7>> previousMocap_;
  bool havePreviousMocap_ = false;
  bool contactBodiesPlaced_ = false;
  int lastContactCount_ = 0;
  double lastContactDepth_ = 0;

  void updateHumanMotion(const mjModel * m, const mjData * d, const float * previousPose, double period)
  {
    liveHumanMotion_.clear();
    if(!previousPose || !(period > 0) || !std::isfinite(period)) return;
    if(!livePreviousData_) livePreviousData_ = mj_makeData(m);
    if(!livePreviousData_) throw std::runtime_error("Cannot allocate previous live human kinematics");
    mju_copy(livePreviousData_->qpos, d->qpos, m->nq);
    for(size_t joint = 0, offset = 0; joint < joints_.size(); ++joint)
    {
      auto * target = livePreviousData_->qpos + m->jnt_qposadr[joints_[joint]];
      const int count = joint ? 4 : 7;
      for(int k = 0; k < count; ++k) target[k] = previousPose[offset+k];
      if(joint == 0)
      {
        mjtNum position[3], orientation[4];
        const auto * rotation = m->body_quat + 4*surfaceBody_;
        mju_rotVecQuat(position,target,rotation);
        mju_add3(target,position,m->body_pos+3*surfaceBody_);
        mju_mulQuat(orientation,rotation,target+3);mju_copy4(target+3,orientation);
      }
      offset += count;
    }
    mj_kinematics(m,livePreviousData_);
    for(const auto & name : regionNames_)
    {
      const int body = m->geom_bodyid[contactGeomByRegion_.at(name)];
      mc_mujoco::SmplhRobotPose motion;
      const Eigen::Map<const Eigen::Vector3d> current(d->xpos+3*body), previous(livePreviousData_->xpos+3*body);
      const Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>> currentRotation(d->xmat+9*body), previousRotation(livePreviousData_->xmat+9*body);
      motion.body_linear_velocity = (current-previous)/period;
      const Eigen::AngleAxisd delta(currentRotation*previousRotation.transpose());
      motion.body_angular_velocity = delta.axis()*delta.angle()/period;
      liveHumanMotion_.push_back(motion);
    }
  }

  void configureContacts(mjModel * m)
  {
    const char * setting = std::getenv("SMPLH_CONTACT_MODE");
    const std::string mode = setting ? setting : "dynamic";
    if(mode != "dynamic" && mode != "kinematic" && mode != "off")
      throw std::runtime_error("SMPLH_CONTACT_MODE must be dynamic, kinematic or off");
    contactsEnabled_ = mode != "off";
    dynamicContacts_ = mode == "dynamic";
    if(!contactsEnabled_) return;
    // Reserve a bit unused anywhere in this scene, retaining existing robot contacts.
    int used = 0;
    for(int g = 0; g < m->ngeom; ++g) used |= m->geom_contype[g] | m->geom_conaffinity[g];
    int bit = 0;
    for(int b = 29; b >= 0; --b) if(!(used & (1 << b))) { bit = 1 << b; break; }
    if(!bit) throw std::runtime_error("No free collision mask bit for SMPL-H contacts");
    std::vector<int> geoms;
    try
    {
      size_t region = 0;
      for(int joint : {0, 15, 16, 18, 20, 17, 19, 21, 1, 4, 7, 2, 5, 8})
      {
        const auto suffix = std::to_string(joint);
        int geom = find(m, mjOBJ_GEOM, (dynamicContacts_ ? "smplh_contact_geom_" : "smplh_contact_kinematic_geom_") + suffix);
        int target = find(m, mjOBJ_GEOM, "smplh_contact_kinematic_geom_" + suffix);
        int mocap = m->body_mocapid[m->geom_bodyid[target]];
        if(mocap < 0) throw std::runtime_error("Contact target is not a mocap body");
        int freeJoint = find(m, mjOBJ_JOINT, "smplh_contact_free_" + suffix);
        if(m->jnt_type[freeJoint] != mjJNT_FREE) throw std::runtime_error("Contact body needs a free joint");
        if(m->geom_type[geom] != mjGEOM_CAPSULE)
          throw std::runtime_error("Contact proxy is not a capsule");
        contactBodies_.emplace_back(mocap, m->jnt_bodyid[joints_[joint]]);
        contactFreeJoints_.push_back(freeJoint);
        contactRegionByGeom_[geom] = region++;
        contactGeomByRegion_[smplh_contact::regions[region - 1]] = geom;
        geoms.push_back(geom);
      }
    }
    catch(const std::exception & e)
    {
      throw std::runtime_error(std::string("SMPL-H contact proxies missing or invalid: ") + e.what()
                               + "; regenerate the cache with smplh_playback.prepare or set SMPLH_CONTACT_MODE=off");
    }
    const std::map<std::string, int> regionJoints = {
      {"torso", 0}, {"head", 15},
      {"left_upper_arm", 16}, {"left_forearm", 18}, {"left_hand", 20},
      {"right_upper_arm", 17}, {"right_forearm", 19}, {"right_hand", 21},
      {"left_thigh", 1}, {"left_lower_leg", 4}, {"left_foot", 7},
      {"right_thigh", 2}, {"right_lower_leg", 5}, {"right_foot", 8}};
    for(const auto & [name, offset] : contactOffsetSettings_)
      contactWorldOffsetsByBody_[m->jnt_bodyid[joints_[regionJoints.at(name)]]] = offset;
    for(const auto & [name, scales] : contactSizeScales_)
    {
      for(const auto & stem : {"smplh_contact_geom_", "smplh_contact_kinematic_geom_"})
      {
        int geom = find(m, mjOBJ_GEOM, std::string(stem) + std::to_string(regionJoints.at(name)));
        if(m->geom_type[geom] != mjGEOM_CAPSULE) throw std::runtime_error("SMPL-H contact region " + name + " is not a capsule");
        m->geom_size[3 * geom] *= scales[0];
        m->geom_size[3 * geom + 1] *= scales[1];
        // Broad-phase collision detection uses these compiled bounds separately
        // from geom_size. Recompute them when a controller enlarges a proxy.
        const mjtNum * size = m->geom_size + 3 * geom;
        mjtNum * bounds = m->geom_aabb + 6 * geom;
        bounds[3] = size[0];
        bounds[4] = size[0];
        bounds[5] = size[0] + size[1];
        m->geom_rbound[geom] = size[0] + size[1];
      }
    }
    const char * prefixSetting = std::getenv("SMPLH_ROBOT_PREFIX");
    const std::string prefix = prefixSetting ? prefixSetting : "kinova_";
    int robots = 0;
    for(int g = 0; g < m->ngeom; ++g)
    {
      const char * body = mj_id2name(m, mjOBJ_BODY, m->geom_bodyid[g]);
      if(body && std::string(body).compare(0, prefix.size(), prefix) == 0 && (m->geom_contype[g] || m->geom_conaffinity[g]))
      {
        m->geom_contype[g] |= bit;
        m->body_contype[m->geom_bodyid[g]] |= bit;
        ++robots;
      }
    }
    if(!robots) throw std::runtime_error("No collision-enabled robot geometries match SMPLH_ROBOT_PREFIX for contacts");
    const char * debug = std::getenv("SMPLH_CONTACT_DEBUG");
    for(int geom : geoms)
    {
      m->geom_conaffinity[geom] = bit;
      m->body_conaffinity[m->geom_bodyid[geom]] |= bit;
      if(debug && std::string(debug) == "1") m->geom_group[geom] = 2;
    }
    contactData_ = mj_makeData(m);
    if(!contactData_) throw std::runtime_error("Cannot allocate SMPL-H contact kinematics data");
    if(const char * path = std::getenv("SMPLH_CONTACT_CSV"))
    {
      contactCsv_.open(path);
      if(!contactCsv_) throw std::runtime_error("Cannot open SMPLH_CONTACT_CSV");
      contactCsv_ << "time_s,contact_index,region,robot_geom,normal_force_N,depth_m\n";
    }
  }

  static void interpolateQuat(mjtNum * out, const float * a, const float * b, double t)
  {
    double dot = 0;
    for(int k = 0; k < 4; ++k) dot += a[k]*b[k];
    const double sign = dot < 0 ? -1 : 1;
    dot = std::min(1.0, std::abs(dot));
    double wa = 1-t, wb = t;
    if(dot < .9995)
    {
      const double angle = std::acos(dot), denom = std::sin(angle);
      wa = std::sin((1-t)*angle)/denom; wb = std::sin(t*angle)/denom;
    }
    for(int k = 0; k < 4; ++k) out[k] = wa*a[k] + wb*sign*b[k];
    mju_normalize4(out);
  }

  static int find(const mjModel * m, mjtObj type, const std::string & name)
  {
    int count = type == mjOBJ_JOINT ? m->njnt : m->ngeom;
    for(int i = 0; i < count; ++i)
    {
      const char * raw = mj_id2name(m, type, i);
      if(!raw) continue;
      const std::string candidate(raw);
      if(candidate == name || (candidate.size() > name.size()
          && candidate.compare(candidate.size() - name.size(), name.size(), name) == 0
          && candidate[candidate.size() - name.size() - 1] == '_')) return i;
    }
    throw std::runtime_error("Missing SMPL-H model element: " + name);
  }
  void initialize(mjModel * m, const mjData * d)
  {
    if(initialized_) return;
    initialized_ = true;
    const char * path = std::getenv("SMPLH_CACHE");
    if(!path) return;
    struct stat pathStat{};
    std::string cachePath(path);
    if(!stat(path, &pathStat) && S_ISDIR(pathStat.st_mode)) cachePath += "/smplh_cache.bin";
    fd_ = ::open(cachePath.c_str(), O_RDONLY);
    if(fd_ < 0) throw std::runtime_error("Cannot open SMPLH_CACHE");
    struct stat st{};
    if(fstat(fd_, &st) || st.st_size < static_cast<off_t>(sizeof(Header))) throw std::runtime_error("Invalid SMPL-H cache");
    bytes_ = static_cast<size_t>(st.st_size);
    mapping_ = mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if(mapping_ == MAP_FAILED) throw std::runtime_error("Cannot map SMPL-H cache");
    const auto * h = static_cast<const Header *>(mapping_);
    smpl_ = !std::memcmp(h->magic, "SMPLC2\0\0", 8);
    nq_ = smpl_ ? 99 : 211;
    if((!smpl_ && std::memcmp(h->magic, "SMPLHC1\0", 8)) || h->nq != nq_ || !h->frames || !h->vertices || !h->faces
       || !(h->fps > 0) || !std::isfinite(h->fps)) throw std::runtime_error("Unsupported or invalid SMPL-H cache header");
    live_.configure(cachePath, smpl_);
    if(const char * policy = std::getenv("SMPL_LIVE_HOLD_FOR_CONTROL"))
    {
      if(std::string(policy) != "0" && std::string(policy) != "1")
        throw std::runtime_error("SMPL_LIVE_HOLD_FOR_CONTROL must be 0 or 1");
      liveHoldForControl_ = live_.enabled && std::string(policy) == "1";
    }
    frameCount_ = h->frames; vertexCount_ = h->vertices; faceCount_ = h->faces; fps_ = h->fps;
    const char * cursor = static_cast<const char *>(mapping_) + sizeof(Header);
    const char * end = static_cast<const char *>(mapping_) + bytes_;
    const auto liveVertexCount = live_.vertices.size() / 3;
    if(live_.enabled && h->vertices != liveVertexCount)
      throw std::runtime_error("Live SMPL requires a version-2 cache with exactly "
                               + std::to_string(liveVertexCount) + " vertices; cache declares "
                               + std::to_string(h->vertices));
    for(uint32_t r = 0; r < h->regions; ++r)
    {
      if(end - cursor < 68) throw std::runtime_error("Truncated SMPL-H region table");
      char name[65] = {}; std::memcpy(name, cursor, 64);
      uint32_t count; std::memcpy(&count, cursor + 64, sizeof(count)); cursor += 68;
      if(count > static_cast<uint64_t>(end - cursor) / 4) throw std::runtime_error("Truncated SMPL-H face region");
      regionNames_.emplace_back(name);
      std::vector<uint32_t> ids(count); std::memcpy(ids.data(), cursor, 4ull * count); cursor += 4 * count;
      for(auto id : ids) if(id >= faceCount_) throw std::runtime_error("SMPL-H region face index out of range");
      regionFaceIds_.push_back(std::move(ids));
    }
    if(smpl_)
    {
      const size_t timingBytes = 8ull * frameCount_ + ((frameCount_ + 3ull) / 4) * 4;
      if(static_cast<size_t>(end - cursor) < timingBytes) throw std::runtime_error("Truncated SMPL timing table");
      timestamps_.resize(frameCount_);
      std::memcpy(timestamps_.data(), cursor, 8ull * frameCount_); cursor += 8ull * frameCount_;
      validity_.assign(cursor, cursor + frameCount_); cursor += ((frameCount_ + 3ull) / 4) * 4;
      for(uint32_t i = 0; i < frameCount_; ++i)
        if(!std::isfinite(timestamps_[i]) || (i && timestamps_[i] <= timestamps_[i-1]) || validity_[i] > 1)
          throw std::runtime_error("Invalid SMPL timestamps or validity");
      if(std::none_of(validity_.begin(), validity_.end(), [](uint8_t v) { return v == 1; }))
        throw std::runtime_error("SMPL cache has no available observations");
    }
    const size_t required = static_cast<size_t>(frameCount_) * (nq_ + 3ull * vertexCount_) * 4
                            + static_cast<size_t>(faceCount_) * 3 * 4;
    if(required != static_cast<size_t>(end - cursor)) throw std::runtime_error("SMPL-H cache size mismatch");
    qpos_ = reinterpret_cast<const float *>(cursor);
    vertices_ = qpos_ + static_cast<size_t>(frameCount_) * nq_;
    faces_ = reinterpret_cast<const uint32_t *>(vertices_ + static_cast<size_t>(frameCount_) * vertexCount_ * 3);
    const char * every = std::getenv("SMPLH_DISTANCE_EVERY");
    if(every) distanceEvery_ = std::max(1, std::atoi(every));
    int geom = find(m, mjOBJ_GEOM, "smplh_surface");
    surfaceGeom_ = geom;
    surfaceBody_ = m->geom_bodyid[geom];
    mesh_ = m->geom_dataid[geom];
    if(mesh_ < 0 || static_cast<uint32_t>(m->mesh_vertnum[mesh_]) != vertexCount_
       || static_cast<uint32_t>(m->mesh_normalnum[mesh_]) != vertexCount_)
      throw std::runtime_error("SMPL-H mesh topology does not match cache");
    // MuJoCo's OBJ compiler recenters mesh assets and stores compensating
    // geom/mesh poses. Clear those asset transforms while retaining the pose
    // of the merged body that places the human in the mc_mujoco scene.
    mju_zero(m->geom_pos + 3 * geom, 3);
    mju_zero(m->geom_quat + 4 * geom, 4);
    m->geom_quat[4 * geom] = 1;
    mju_zero(m->mesh_pos + 3 * mesh_, 3);
    mju_zero(m->mesh_quat + 4 * mesh_, 4);
    m->mesh_quat[4 * mesh_] = 1;
    for(int i = 0; i < (smpl_ ? 24 : 52); ++i) joints_.push_back(find(m, mjOBJ_JOINT, i ? "smplh_joint_" + std::to_string(i) : "smplh_root"));
    // mc_mujoco assigns objects.human.init_pos to the first free joint,
    // whereas the display mesh belongs to a separate fixed body. Capture
    // that placement before the cached free-joint pose overwrites it.
    const auto * initialRoot = d->qpos + m->jnt_qposadr[joints_[0]];
    mju_copy3(m->body_pos + 3 * surfaceBody_, initialRoot);
    mju_copy4(m->body_quat + 4 * surfaceBody_, initialRoot + 3);
    loop_ = std::getenv("SMPLH_LOOP") && std::string(std::getenv("SMPLH_LOOP")) == "1";
    if(const char * frozen = std::getenv("SMPLH_FREEZE_FRAME"))
    {
      char * end = nullptr;
      const long value = std::strtol(frozen, &end, 10);
      if(end == frozen || *end || value < 0 || static_cast<unsigned long>(value) >= frameCount_)
        throw std::runtime_error("SMPLH_FREEZE_FRAME must be a valid nonnegative cache frame");
      freezeFrame_ = static_cast<int>(value);
    }
    const char * prefix = std::getenv("SMPLH_ROBOT_PREFIX");
    const char * groupText = std::getenv("SMPLH_ROBOT_GROUP");
    int group = groupText ? std::atoi(groupText) : 2;
    distanceEnabled_ = !(std::getenv("SMPLH_DISTANCE_DISABLE")
                         && std::string(std::getenv("SMPLH_DISTANCE_DISABLE")) == "1");
    if(smpl_)
    {
      if(std::getenv("SMPL_STATIONARY_ROBOT") && std::string(std::getenv("SMPL_STATIONARY_ROBOT")) == "1")
      {
        const std::string robotPrefix = prefix ? prefix : "kinova_";
        for(int number = 1; number <= 7; ++number)
        {
          const auto name = robotPrefix + "joint_" + std::to_string(number);
          const int joint = mj_name2id(m, mjOBJ_JOINT, name.c_str());
          if(joint < 0 || m->jnt_type[joint] != mjJNT_HINGE)
            throw std::runtime_error("Stationary SMPL replay requires seven robot hinge joints");
          stationaryRobotJoints_.push_back(joint);
          stationaryRobotPose_.push_back(d->qpos[m->jnt_qposadr[joint]]);
        }
      }
      contactsEnabled_ = false;
      // Preserve the legacy SMPL_DISTANCE_GEOMETRY comparison setting only
      // when no controller SSMPFL geometry was selected.
      if(!distanceGeometryConfigured_)
      {
        const char * comparison = std::getenv("SMPL_DISTANCE_GEOMETRY");
        distanceGeometry_ = comparison ? comparison : "collision";
      }
      if(distanceGeometry_ != "mesh" && distanceGeometry_ != "collision")
        throw std::runtime_error("SMPL_DISTANCE_GEOMETRY must be mesh or collision");
      for(const auto & name : regionNames_)
        contactGeomByRegion_[name] = find(m, mjOBJ_GEOM, "smpl_capsule_" + name);
    }
    else configureContacts(m);
    if(distanceEnabled_)
    {
      std::vector<int> capsuleGeoms;
      if(distanceGeometry_ == "collision")
      {
        if(!contactsEnabled_ && !smpl_)
          throw std::runtime_error("SSMPFL.SeparationGeometry=collision requires SMPLH_CONTACT_MODE to be enabled");
        for(const auto & name : regionNames_)
        {
          const auto found = contactGeomByRegion_.find(name);
          if(found == contactGeomByRegion_.end())
            throw std::runtime_error("Missing SMPL-H contact capsule for distance region: " + name);
          capsuleGeoms.push_back(found->second);
        }
      }
      distanceWorker_.configure(m, regionFaceIds_, regionNames_, faces_, prefix ? prefix : "kinova_", group,
                                true, capsuleGeoms);
    }
  }

public:
  SmplhBridge() = default;
  SmplhBridge(const SmplhBridge &) = delete;
  template<typename Config>
  void configureDistanceGeometry(const Config & controllerConfig)
  {
    if(initialized_) throw std::runtime_error("Configure SMPL-H separation geometry before playback initialization");
    distanceGeometryConfigured_ = controllerConfig.has("SSMPFL");
    distanceGeometry_ = distanceGeometryConfigured_ ? "collision" : "mesh";
    if(distanceGeometryConfigured_)
    {
      controllerConfig("SSMPFL")("SeparationGeometry", distanceGeometry_);
      controllerConfig("SSMPFL")("MaxSampleAgeSeconds", visualMaxSampleAge_);
    }
    if(distanceGeometry_ != "mesh" && distanceGeometry_ != "collision")
      throw std::runtime_error("SSMPFL.SeparationGeometry must be mesh or collision");
    if(!std::isfinite(visualMaxSampleAge_) || visualMaxSampleAge_ <= 0)
      throw std::runtime_error("SSMPFL.MaxSampleAgeSeconds must be positive and finite");
  }
  template<typename Config>
  void configureContactSizes(const Config & controllerConfig)
  {
    if(initialized_) throw std::runtime_error("Configure SMPL-H contact sizes before playback initialization");
    contactSizeScales_.clear();
    contactOffsetSettings_.clear();
    if(!controllerConfig.has("SMPLHContactSizes")) return;
    const auto settings = controllerConfig("SMPLHContactSizes");
    if(!settings.isObject()) throw std::runtime_error("SMPLHContactSizes must map region names to scales");
    const std::vector<std::string> regions = {
      "torso", "head", "left_upper_arm", "left_forearm", "left_hand",
      "right_upper_arm", "right_forearm", "right_hand", "left_thigh",
      "left_lower_leg", "left_foot", "right_thigh", "right_lower_leg", "right_foot"};
    auto positive = [](double value, const std::string & label) {
      if(!std::isfinite(value) || value <= 0) throw std::runtime_error(label + " must be positive and finite");
      return value;
    };
    for(const auto & name : settings.keys())
    {
      if(std::find(regions.begin(), regions.end(), name) == regions.end())
        throw std::runtime_error("Unknown SMPL-H contact size region: " + name);
      const auto value = settings(name);
      std::array<double, 2> scales = {1, 1};
      if(value.isNumeric())
      {
        double scale = positive(static_cast<double>(value), name);
        scales = {scale, scale};
      }
      else if(value.isObject())
      {
        for(const auto & key : value.keys())
          if(key != "scale" && key != "radius_scale" && key != "length_scale" && key != "offset_world_m")
            throw std::runtime_error("Invalid SMPL-H contact size key: " + name + "." + key);
        double base = positive(value.has("scale") ? static_cast<double>(value("scale")) : 1, name + ".scale");
        scales = {base, base};
        if(value.has("radius_scale")) scales[0] *= positive(static_cast<double>(value("radius_scale")), name + ".radius_scale");
        if(value.has("length_scale")) scales[1] *= positive(static_cast<double>(value("length_scale")), name + ".length_scale");
        if(value.has("offset_world_m"))
        {
          const auto offset = value("offset_world_m");
          if(!offset.isArray() || offset.size() != 3)
            throw std::runtime_error(name + ".offset_world_m must have three values");
          std::array<double, 3> displacement;
          for(int axis = 0; axis < 3; ++axis)
          {
            displacement[axis] = static_cast<double>(offset[axis]);
            if(!std::isfinite(displacement[axis]))
              throw std::runtime_error(name + ".offset_world_m must be finite");
          }
          contactOffsetSettings_[name] = displacement;
        }
      }
      else throw std::runtime_error("Invalid SMPL-H contact size for region: " + name);
      contactSizeScales_[name] = scales;
    }
  }
  ~SmplhBridge()
  {
    if(contactData_) mj_deleteData(contactData_);
    if(livePreviousData_) mj_deleteData(livePreviousData_);
    if(mapping_ != MAP_FAILED) munmap(mapping_, bytes_);
    if(fd_ >= 0) close(fd_);
  }
  // Called immediately before mj_step. Scratch kinematics never alters the
  // dynamic robot state or the discrete mesh frames used by distance queries.
  void beforeStep(mjModel * m, mjData * d)
  {
    initialize(m, d);
    holdStationaryRobot(m, d);
    if(mapping_ == MAP_FAILED || !contactsEnabled_ || !std::isfinite(d->time) || d->time < 0) return;
    if(d->time < contactForces_.time) { contactBodiesPlaced_ = false; havePreviousMocap_ = false; }
    double sample = d->time * fps_;
    if(freezeFrame_ >= 0) sample = freezeFrame_;
    else if(loop_) sample = std::fmod(sample, static_cast<double>(frameCount_));
    else sample = std::min(sample, static_cast<double>(frameCount_ - 1));
    const uint32_t first = static_cast<uint32_t>(std::floor(sample));
    // Hold the final pose until wrapping; never interpolate across a loop teleport.
    const uint32_t second = std::min(first + 1, frameCount_ - 1);
    const double alpha = sample - first;
    const float * a = qpos_ + static_cast<size_t>(nq_)*first;
    const float * b = qpos_ + static_cast<size_t>(nq_)*second;
    for(size_t j = 0, offset = 0; j < joints_.size(); ++j)
    {
      mjtNum * target = contactData_->qpos + m->jnt_qposadr[joints_[j]];
      if(j == 0)
      {
        mjtNum local[3];
        for(int k = 0; k < 3; ++k) local[k] = (1-alpha)*a[k] + alpha*b[k];
        mju_rotVecQuat(target, local, m->body_quat + 4*surfaceBody_);
        mju_addTo3(target, m->body_pos + 3*surfaceBody_);
        mjtNum quat[4];
        interpolateQuat(quat, a+3, b+3, alpha);
        mju_mulQuat(target+3, m->body_quat + 4*surfaceBody_, quat);
      }
      else interpolateQuat(target, a+offset, b+offset, alpha);
      offset += j ? 4 : 7;
    }
    mj_kinematics(m, contactData_);
    for(const auto & body : contactBodies_)
    {
      mju_copy3(d->mocap_pos + 3*body.first, contactData_->xpos + 3*body.second);
      if(const auto offset = contactWorldOffsetsByBody_.find(body.second); offset != contactWorldOffsetsByBody_.end())
        mju_addTo3(d->mocap_pos + 3*body.first, offset->second.data());
      mju_copy4(d->mocap_quat + 4*body.first, contactData_->xquat + 4*body.second);
    }
    if(!contactBodiesPlaced_)
    {
      for(size_t i = 0; i < contactBodies_.size(); ++i)
      {
        const int q = m->jnt_qposadr[contactFreeJoints_[i]];
        mju_copy3(d->qpos + q, d->mocap_pos + 3*contactBodies_[i].first);
        mju_copy4(d->qpos + q + 3, d->mocap_quat + 4*contactBodies_[i].first);
      }
      contactBodiesPlaced_ = true;
    }
  }
  // Project position-servo targets onto the non-penetrating contact halfspaces.
  // The human still follows mocap; MuJoCo's solver supplies the actual force.
  void guardPositionControls(const mjModel * m, mjData * d)
  {
    if(!contactsEnabled_ || mapping_ == MAP_FAILED) return;
    mj_forward(m, d); // Include the human pose just set by beforeStep.
    const char * setting = std::getenv("SMPLH_ROBOT_PREFIX");
    const std::string prefix = setting ? setting : "kinova_";
    std::vector<int> actuators, dofs;
    std::vector<mjtNum> delta;
    for(int a = 0; a < m->nu; ++a)
    {
      if(m->actuator_trntype[a] != mjTRN_JOINT || m->actuator_biastype[a] != mjBIAS_AFFINE
         || m->actuator_biasprm[mjNBIAS*a + 1] >= 0) continue;
      int joint = m->actuator_trnid[2*a];
      if(joint < 0 || (m->jnt_type[joint] != mjJNT_HINGE && m->jnt_type[joint] != mjJNT_SLIDE)) continue;
      const char * body = mj_id2name(m, mjOBJ_BODY, m->jnt_bodyid[joint]);
      if(!body || std::string(body).compare(0, prefix.size(), prefix) != 0) continue;
      int q = m->jnt_qposadr[joint];
      actuators.push_back(a);
      dofs.push_back(m->jnt_dofadr[joint]);
      delta.push_back(d->ctrl[a] - d->qpos[q]);
    }
    if(previousMocap_.size() != static_cast<size_t>(m->nmocap))
      previousMocap_.resize(m->nmocap);
    if(actuators.empty()) return;
    std::vector<mjtNum> jac(3ull*m->nv);
    for(int pass = 0; pass < 4; ++pass)
      for(int c = 0; c < d->ncon; ++c)
      {
        const auto & contact = d->contact[c];
        int humanSide = -1;
        for(int side = 0; side < 2; ++side)
        {
          if(contactRegionByGeom_.count(contact.geom[side]))
            humanSide = side;
        }
        if(humanSide < 0) continue;
        const int robotGeom = contact.geom[1-humanSide];
        const int robotBody = m->geom_bodyid[robotGeom];
        const char * name = mj_id2name(m, mjOBJ_BODY, robotBody);
        if(!name || std::string(name).compare(0, prefix.size(), prefix) != 0) continue;
        mj_jac(m, d, jac.data(), nullptr, contact.pos, robotBody);
        std::vector<mjtNum> row(delta.size());
        mjtNum inward = 0, norm2 = 0;
        // MuJoCo's normal points from geom[0] toward geom[1]. The robot
        // must move in the opposite direction when it is geom[0].
        const mjtNum sign = humanSide == 0 ? 1 : -1;
        for(size_t i = 0; i < delta.size(); ++i)
        {
          int dof = dofs[i];
          row[i] = sign*(contact.frame[0]*jac[dof] + contact.frame[1]*jac[m->nv+dof]
                         + contact.frame[2]*jac[2*m->nv+dof]);
          inward += row[i]*delta[i];
          norm2 += row[i]*row[i];
        }
        mjtNum required = 0;
        const int mocap = contactBodies_[contactRegionByGeom_.at(contact.geom[humanSide])].first;
        if(havePreviousMocap_ && mocap >= 0)
        {
          const auto & previous = previousMocap_[mocap];
          mjtNum local[3], previousOffset[3], previousPoint[3];
          mju_sub3(local, contact.pos, d->mocap_pos + 3*mocap);
          mjtNum conjugate[4];
          mju_negQuat(conjugate, d->mocap_quat + 4*mocap);
          mju_rotVecQuat(local, local, conjugate);
          mju_rotVecQuat(previousOffset, local, previous.data()+3);
          mju_add3(previousPoint, previous.data(), previousOffset);
          for(int k = 0; k < 3; ++k)
            required += sign*contact.frame[k]*(contact.pos[k]-previousPoint[k]);
          required = std::clamp(required, mjtNum(-.005), mjtNum(.005));
        }
        if(inward < required && norm2 > 1e-12)
          for(size_t i = 0; i < delta.size(); ++i) delta[i] += (required-inward)*row[i]/norm2;
      }
    for(size_t i = 0; i < actuators.size(); ++i)
    {
      int a = actuators[i], joint = m->actuator_trnid[2*a];
      mjtNum target = d->qpos[m->jnt_qposadr[joint]] + delta[i];
      if(m->actuator_ctrllimited[a])
        target = std::clamp(target, m->actuator_ctrlrange[2*a], m->actuator_ctrlrange[2*a+1]);
      d->ctrl[a] = target;
    }
    for(int k = 0; k < m->nmocap; ++k)
    {
      mju_copy3(previousMocap_[k].data(), d->mocap_pos + 3*k);
      mju_copy4(previousMocap_[k].data()+3, d->mocap_quat + 4*k);
    }
    havePreviousMocap_ = true;
  }

  void captureContactStats(const mjModel * m, const mjData * d)
  {
    contactStats(m, d, lastContactCount_, lastContactDepth_);
    if(d->time < contactForces_.time) contactPeaks_.fill(0);
    contactForces_ = {};
    contactForces_.valid = mapping_ != MAP_FAILED && contactsEnabled_;
    contactForces_.time = d->time;
    for(int i = 0; i < d->ncon; ++i)
    {
      const auto & c = d->contact[i];
      int humanSide = contactRegionByGeom_.count(c.geom[0]) ? 0 : contactRegionByGeom_.count(c.geom[1]) ? 1 : -1;
      if(humanSide < 0 || c.efc_address < 0) continue;
      const size_t region = contactRegionByGeom_.at(c.geom[humanSide]);
      mjtNum wrench[6] = {};
      mj_contactForce(m, d, i, wrench);
      const double normal = std::max(0.0, static_cast<double>(wrench[0]));
      contactForces_.positiveNormalSumN[region] += normal;
      const char * robot = mj_id2name(m, mjOBJ_GEOM, c.geom[1-humanSide]);
      if(contactCsv_) contactCsv_ << d->time << ',' << i << ',' << smplh_contact::regions[region]
                                  << ',' << (robot ? robot : "") << ',' << normal << ','
                                  << std::max(0.0, -static_cast<double>(c.dist)) << '\n';
    }
    for(size_t i = 0; i < contactPeaks_.size(); ++i)
      contactPeaks_[i] = std::max(contactPeaks_[i], contactForces_.positiveNormalSumN[i]);
    contactForces_.peakPositiveNormalSumN = contactPeaks_;
  }
  void setContactSelection(const smplh_contact::Selection & selection) { contactSelection_ = selection; }

  void captureExternalJointTorqueNorm(const mjModel * m, const mjData * d,
                                      const std::vector<int> & robotDofs)
  {
    double norm2 = 0;
    for(int dof : robotDofs)
      if(dof >= 0 && dof < m->nv)
      {
        const double external = d->qfrc_constraint[dof] + d->qfrc_passive[dof];
        norm2 += external * external;
      }
    contactForces_.externalJointTorqueNormNm = std::sqrt(norm2);
  }

  // Compare forces at the controller's currently selected closest point. The
  // MuJoCo value is the normal component at the nearest solved manifold point;
  // the torque value is the least-squares projection onto J(point)^T * (-normal).
  void captureSelectedPointComparison(const mjModel * m, const mjData * d,
                                      const std::vector<int> & robotDofs, const std::string & robotPrefix)
  {
    contactForces_.selectedPointValid = false;
    if(!contactSelection_.valid || contactSelection_.region >= smplh_contact::regions.size()
       || std::abs(d->time - contactSelection_.time) > 0.1
       || robotDofs.empty()) return;
    const auto & selection = contactSelection_;
    int body = mj_name2id(m, mjOBJ_BODY, selection.robotBody.c_str());
    if(body < 0)
    {
      std::string prefix = robotPrefix;
      if(!prefix.empty() && prefix.back() != '_') prefix += '_';
      body = mj_name2id(m, mjOBJ_BODY, (prefix + selection.robotBody).c_str());
    }
    if(body < 0) return;
    mjtNum point[3] = {selection.position[0], selection.position[1], selection.position[2]};
    mjtNum normal[3] = {selection.normal[0], selection.normal[1], selection.normal[2]};
    if(!std::isfinite(point[0]) || !std::isfinite(point[1]) || !std::isfinite(point[2])
       || !std::isfinite(normal[0]) || !std::isfinite(normal[1]) || !std::isfinite(normal[2])) return;
    if(mju_norm3(normal) < 1e-9) return;
    mju_normalize3(normal);

    int best = -1;
    double bestDistance = std::numeric_limits<double>::infinity();
    for(int i = 0; i < d->ncon; ++i)
    {
      const auto & c = d->contact[i];
      if(c.efc_address < 0) continue;
      int humanSide = contactRegionByGeom_.count(c.geom[0]) ? 0 : contactRegionByGeom_.count(c.geom[1]) ? 1 : -1;
      if(humanSide < 0 || contactRegionByGeom_.at(c.geom[humanSide]) != selection.region) continue;
      if(m->geom_bodyid[c.geom[1-humanSide]] != body) continue;
      const double distance = mju_dist3(c.pos, point);
      if(distance < bestDistance) { best = i; bestDistance = distance; }
    }
    if(best < 0) return;

    const auto & c = d->contact[best];
    mjtNum wrench[6] = {};
    mj_contactForce(m, d, best, wrench);
    // Contact frame's first axis points from geom0 to geom1. The contact
    // wrench is the force applied to geom1; orient it as force on the robot.
    const int robotSide = m->geom_bodyid[c.geom[0]] == body ? 0 : 1;
    const double sign = robotSide == 1 ? 1.0 : -1.0;
    double worldForce[3] = {};
    for(int axis = 0; axis < 3; ++axis)
      for(int k = 0; k < 3; ++k) worldForce[k] += sign * wrench[axis] * c.frame[3*axis+k];
    const double mujocoForce = std::max(0.0, -(worldForce[0]*normal[0] + worldForce[1]*normal[1]
                                                + worldForce[2]*normal[2]));

    std::vector<mjtNum> jacp(3 * m->nv), jacr(3 * m->nv);
    mj_jac(m, d, jacp.data(), jacr.data(), point, body);
    double dot = 0, norm2 = 0;
    for(int dof : robotDofs)
    {
      if(dof < 0 || dof >= m->nv) continue;
      double jn = 0;
      // The selected normal points robot-to-human; the contact force on the
      // robot acts in the opposite direction.
      for(int k = 0; k < 3; ++k) jn -= jacp[k*m->nv+dof] * normal[k];
      const double external = d->qfrc_constraint[dof]; // passive torque is not contact load
      dot += jn * external;
      norm2 += jn * jn;
    }
    if(norm2 <= 1e-12) return;
    const double torqueForce = std::max(0.0, dot / norm2);
    contactForces_.selectedPointValid = true;
    contactForces_.selectedPointTime = d->time;
    contactForces_.selectedRegion = selection.region;
    contactForces_.selectedTorqueForceN = torqueForce;
    contactForces_.selectedMujocoForceN = mujocoForce;
    contactForces_.selectedForceDifferenceN = torqueForce - mujocoForce;
    contactForces_.selectedContactPointDistanceM = bestDistance;
  }
  smplh_contact::Snapshot contactForces() const { return contactForces_; }
  void latestContactStats(int & count, double & deepest) const
  {
    count = lastContactCount_;
    deepest = lastContactDepth_;
  }

  // Counts physical contacts involving a fitted human proxy after mj_step.
  void contactStats(const mjModel * m, const mjData * d, int & count, double & deepest) const
  {
    count = 0;
    deepest = 0;
    for(int i = 0; i < d->ncon; ++i)
    {
      const auto & contact = d->contact[i];
      bool human = false;
      for(int side = 0; side < 2; ++side)
      {
        if(contactRegionByGeom_.count(contact.geom[side])) human = true;
      }
      if(human)
      {
        ++count;
        deepest = std::max(deepest, -static_cast<double>(contact.dist));
      }
    }
  }
  const std::vector<int> & skeletonJoints() const { return joints_; }
  const SmplLiveInput & liveInput() const { return live_; }
  struct VelocitySample
  {
    const float * previous = nullptr;
    const float * current = nullptr;
    double period = 0;
  };
  VelocitySample skeletonVelocitySample() const
  {
    if(live_.enabled)
    {
      if(live_.fresh() && live_.previousPose.size() == 99 && live_.previousPeriod > 0)
      {
        return {live_.previousPose.data(), live_.pose.data(), live_.previousPeriod};
      }
      return {};
    }
    if(freezeFrame_ >= 0 || frame_ == 0 || frame_ >= frameCount_ || frame_ + 1 == frameCount_
       || (smpl_ && (!validity_[frame_] || !validity_[frame_ - 1])))
    {
      return {};
    }
    const auto period = smpl_ ? timestamps_[frame_] - timestamps_[frame_ - 1] : 1. / fps_;
    return {qpos_ + static_cast<size_t>(frame_ - 1) * nq_, qpos_ + static_cast<size_t>(frame_) * nq_, period};
  }
  bool skeletonPoseAcquired() const { return live_.enabled ? live_.havePose : !smpl_ || havePose_; }
  bool skeletonPoseFresh() const { return live_.enabled ? live_.fresh() : !smpl_ || !stale_; }

  void resetTrackingVelocity()
  {
    live_.previousPose.clear();
    live_.previousVertices.clear();
    live_.previousPeriod = 0;
    liveHumanMotion_.clear();
  }

  void update(mjModel * m, mjData * d)
  {
    initialize(m, d);
    holdStationaryRobot(m, d);
    if(mapping_ == MAP_FAILED) return;
    if(!std::isfinite(d->time) || d->time < 0) return;
    simulationTime_ = d->time;
    uint64_t index = static_cast<uint64_t>(std::floor(d->time * fps_ + 1e-9));
    uint32_t next = freezeFrame_ >= 0 ? static_cast<uint32_t>(freezeFrame_)
                  : loop_ ? index % frameCount_ : static_cast<uint32_t>(std::min<uint64_t>(index, frameCount_ - 1));
    if(smpl_)
    {
      next = freezeFrame_ >= 0 ? static_cast<uint32_t>(freezeFrame_) : recordedFrame(d->time);
      if(live_.enabled)
      {
        live_.poll(); next = live_.poseRevision;
        stale_ = !live_.fresh(); havePose_ = live_.havePose;
      }
      else
      {
        stale_ = !validity_[next];
        havePose_ = std::any_of(validity_.begin(), validity_.begin() + next + 1, [](uint8_t v) { return v == 1; });
      }
      // Keep the last known human opaque; amber indicates held tracking. Hide only before any valid pose.
      m->geom_rgba[4 * surfaceGeom_] = stale_ ? .95f : .65f;
      m->geom_rgba[4 * surfaceGeom_ + 1] = stale_ ? .55f : .75f;
      m->geom_rgba[4 * surfaceGeom_ + 2] = stale_ ? .15f : .85f;
      m->geom_rgba[4 * surfaceGeom_ + 3] = !havePose_ ? 0.f : (live_.enabled ? 1.f : stale_ ? .4f : 1.f);
    }
    const float * v = live_.enabled ? live_.vertices.data() : vertices_ + static_cast<size_t>(next) * vertexCount_ * 3;
    const float * pose = live_.enabled && havePose_ ? live_.pose.data() : qpos_ + static_cast<size_t>(live_.enabled ? 0 : next) * nq_;
    if(live_.enabled && !havePose_) v = vertices_;
    for(size_t j = 0, offset = 0; j < joints_.size(); ++j)
    {
      int id = joints_[j], nq = j ? 4 : 7, nv = j ? 3 : 6;
      for(int k = 0; k < nq; ++k) d->qpos[m->jnt_qposadr[id] + k] = pose[offset + k];
      if(j == 0)
      {
        // The visual mesh is placed by the fixed scene body. Apply the same
        // placement to the animated free root so debug geoms stay aligned.
        auto * root = d->qpos + m->jnt_qposadr[id];
        const auto * rotation = m->body_quat + 4 * surfaceBody_;
        mjtNum position[3], orientation[4];
        mju_rotVecQuat(position, root, rotation);
        mju_add3(root, position, m->body_pos + 3 * surfaceBody_);
        mju_mulQuat(orientation, rotation, root + 3);
        mju_copy4(root + 3, orientation);
      }
      mju_zero(d->qvel + m->jnt_dofadr[id], nv);
      offset += nq;
    }
    // The skeleton has a free joint and MuJoCo advances it during mj_step.
    // Restore its cached pose even while a frame is held (including freeze
    // and the final frame), or its geoms fall below the fixed display mesh.
    mj_forward(m, d);
    if(smpl_ && next != frame_)
    {
      const float * previousPose = nullptr;
      double period = 0;
      if(live_.enabled)
      {
        if(live_.valid && live_.previousPose.size() == nq_)
        { previousPose = live_.previousPose.data(); period = live_.previousPeriod; }
      }
      else if(next > 0 && frame_ != UINT32_MAX && next > frame_
              && validity_[next] && validity_[next-1])
      { previousPose = qpos_ + static_cast<size_t>(next-1) * nq_; period = timestamps_[next] - timestamps_[next-1]; }
      updateHumanMotion(m, d, previousPose, period);
    }
    if(next != frame_)
    {
      int va = m->mesh_vertadr[mesh_], na = m->mesh_normaladr[mesh_];
      std::copy(v, v + 3 * vertexCount_, m->mesh_vert + 3 * va);
      std::vector<mjtNum> normals(3ull * vertexCount_, 0);
      for(uint32_t f = 0; f < faceCount_; ++f)
      {
        uint32_t a=faces_[3*f], b=faces_[3*f+1], c=faces_[3*f+2];
        if(a>=vertexCount_ || b>=vertexCount_ || c>=vertexCount_) throw std::runtime_error("SMPL-H face index out of range");
        mjtNum e1[3], e2[3], n[3];
        for(int k=0;k<3;++k) { e1[k]=v[3*b+k]-v[3*a+k]; e2[k]=v[3*c+k]-v[3*a+k]; }
        mju_cross(n,e1,e2);
        for(int k=0;k<3;++k) { normals[3*a+k]+=n[k]; normals[3*b+k]+=n[k]; normals[3*c+k]+=n[k]; }
      }
      for(uint32_t i=0;i<vertexCount_;++i) mju_normalize3(normals.data()+3*i);
      std::copy(normals.begin(), normals.end(), m->mesh_normal + 3 * na);
      frame_=next; dirty_=true;
    }
    beforeStep(m, d);
    if(contactsEnabled_) mj_forward(m, d);
    // MuJoCo precomputes the pose of this fixed geom when loading the OBJ.
    // Clearing geom_pos above does not clear that compiled world pose, so the
    // displayed mesh otherwise retains the OBJ center offset above the proxies.
    mju_copy3(d->geom_xpos + 3 * surfaceGeom_, d->xpos + 3 * surfaceBody_);
    mju_copy(d->geom_xmat + 9 * surfaceGeom_, d->xmat + 9 * surfaceBody_, 9);
    if(distanceEnabled_ && (!smpl_ || (havePose_ && (live_.enabled || !stale_))) && (++steps_ % distanceEvery_ == 0 || sequence_ == 0))
    {
      const bool held = live_.enabled ? (!live_.fresh() || holdingHumanForControl()) : (freezeFrame_ >= 0 || (smpl_ ? next == frameCount_ - 1 : (!loop_ && index >= frameCount_ - 1)));
      // Backward material-vertex difference at the cache frame interval. No
      // future frame is accessed; the first/loop-wrap frame has no estimate.
      const float * previous = live_.enabled
          ? (live_.previousVertices.empty() ? nullptr : live_.previousVertices.data())
          : (!held && next > 0 && (!smpl_ || validity_[next-1])
             ? vertices_ + static_cast<size_t>(next - 1) * vertexCount_ * 3 : nullptr);
      // In explicit simulation hold mode the modeled human is stationary;
      // these are model velocities, not new measurements of the real person.
      std::vector<mc_mujoco::SmplhRobotPose> heldMotion;
      const auto * motion = smpl_ && (!live_.enabled || live_.fresh()) ? &liveHumanMotion_ : nullptr;
      if(held && (live_.enabled || !liveHumanMotion_.empty()))
      { heldMotion.resize(regionNames_.size()); motion = &heldMotion; }
      distanceWorker_.submit(++sequence_, next, d->time, v, vertexCount_, previous,
                             (live_.enabled ? live_.previousPeriod : (smpl_ && next > 0 ? timestamps_[next] - timestamps_[next-1] : 1.0 / fps_)), held, d, m, surfaceGeom_, smpl_, motion);
    }
    if(live_.enabled && SmplLiveInput::now()-liveStatusTime_ >= .2)
    {
      liveStatusTime_ = SmplLiveInput::now();
      if(const char * path = std::getenv("SMPL_LIVE_STATUS_PATH"))
      {
        const auto sample = snapshot();
        const std::string temporary = std::string(path)+".tmp";
        std::ofstream status(temporary);
        status << "{\"received_frames\":" << live_.receivedFrames
               << ",\"sequence\":" << live_.sequence << ",\"pose_revision\":" << frame_
               << ",\"source_time_s\":" << live_.sourceTime
               << ",\"source_age_s\":" << (live_.received > 0 ? SmplLiveInput::now()-live_.received : -1)
               << ",\"stale\":" << (stale_ ? "true" : "false")
               << ",\"snapshot_ready\":" << (sample.ready ? "true" : "false")
               << ",\"distance_geometry\":\"" << distanceGeometry_ << "\""
               << ",\"distance_total_pairs\":" << sample.total_pairs
               << ",\"distance_sequence\":" << sample.sequence
               << ",\"distance_age_s\":" << d->time - sample.sample_simulation_time
               << ",\"distance_query_s\":" << sample.worker_duration_seconds
               << ",\"geometry_ready\":" << (visualSnapshot().ready ? "true" : "false")
               << ",\"human_pose_held\":" << (humanPoseHeld() ? "true" : "false")
               << ",\"controller_hold_policy\":" << (liveHoldForControl_ ? "true" : "false")
               << ",\"controller_using_held_pose\":" << ((holdingHumanForControl() || (sample.ready && sample.motion_frame < frame_)) ? "true" : "false")
               << ",\"snapshot_frame\":" << sample.motion_frame
               << ",\"rejected_frames\":" << live_.rejectedFrames
               << ",\"root_position_m\":[" << live_.pose[0] << ',' << live_.pose[1] << ',' << live_.pose[2] << "]}\n";
        status.close(); std::rename(temporary.c_str(),path);
      }
    }
  }
  human_robot_distance::Snapshot snapshot() const
  {
    auto result = distanceWorker_.latest();
    // The distance worker runs asynchronously. In live hold mode, keep its last
    // completed geometry usable while it computes distances for a newer pose.
    // The controller still checks sample age and robot witness agreement.
    const bool pendingLivePose = live_.enabled && liveHoldForControl_ && havePose_
                              && result.ready && result.motion_frame < frame_;
    if(smpl_ && (!havePose_ || (result.motion_frame != frame_ && !pendingLivePose)
       || ((!live_.enabled || !liveHoldForControl_) && (stale_ || (live_.enabled && !live_.fresh()))))) result.ready = false;
    if(holdingHumanForControl() || pendingLivePose)
    {
      result.playback_frozen = true;
      for(auto & region : result.regions)
      {
        region.human_velocity = {0,0,0};
        region.human_velocity_valid = true;
      }
    }
    return result;
  }
  bool holdingHumanForControl() const
  {
    return live_.enabled && liveHoldForControl_ && live_.havePose && (!live_.fresh() || liveHumanMotion_.empty());
  }
  bool controlHoldEnabled() const { return liveHoldForControl_; }
  const std::string & distanceGeometry() const { return distanceGeometry_; }
  bool humanPoseHeld() const { return live_.enabled && live_.havePose && !live_.fresh(); }
  human_robot_distance::Snapshot visualSnapshot() const
  {
    if(!live_.enabled) return snapshot();
    auto result = distanceWorker_.latest();
    // Keep the last completed overlay during a live pose handoff only while
    // its distance sample is within the controller's configured age limit.
    const bool pendingLivePose = liveHoldForControl_ && result.ready && result.motion_frame < frame_;
    const double age = simulationTime_ - result.sample_simulation_time;
    if(!havePose_ || (result.motion_frame != frame_ && !pendingLivePose)
       || !std::isfinite(age) || age < 0 || age > visualMaxSampleAge_) result.ready = false;
    return result;
  }
  void renderDistanceOverlay(mjvScene * scene) const
  {
    if(!distanceEnabled_ || !scene) return;
    const auto distances = visualSnapshot();
    if(!distances.ready) return;
    const mjtNum geomSize[3] = {0.012, 0.024, 0.03};
    const mjtNum identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const mjtNum origin[3] = {0, 0, 0};
    const float humanColor[4] = {0.1f, 0.9f, 1.0f, 1.0f};
    const float robotColor[4] = {1.0f, 0.55f, 0.1f, 1.0f};
    const bool held = humanPoseHeld();
    const float arrowColor[4] = {held ? 1.0f : .25f, held ? .65f : 1.0f, held ? .1f : .35f, 1.0f};
    // Keep one visible arrow per human region; the worker still publishes and
    // constrains all region/link pairs.
    std::map<std::string, const human_robot_distance::RegionDistance *> closest;
    for(const auto & region : distances.regions)
    {
      auto & chosen = closest[region.region];
      if(!chosen || region.distance < chosen->distance) chosen = &region;
    }
    for(const auto & entry : closest)
    {
      const auto & region = *entry.second;
      if(!region.closest_points_valid || scene->ngeom + 3 > scene->maxgeom) continue;
      mjtNum human[3], robot[3];
      for(int axis = 0; axis < 3; ++axis)
      {
        human[axis] = region.human_point[axis];
        robot[axis] = region.robot_point[axis];
      }
      const int humanId = scene->ngeom++;
      mjv_initGeom(&scene->geoms[humanId], mjGEOM_SPHERE, geomSize, human, identity, humanColor);
      scene->geoms[humanId].category = mjCAT_DECOR;
      scene->geomorder[humanId] = humanId;
      const int robotId = scene->ngeom++;
      mjv_initGeom(&scene->geoms[robotId], mjGEOM_SPHERE, geomSize, robot, identity, robotColor);
      scene->geoms[robotId].category = mjCAT_DECOR;
      scene->geomorder[robotId] = robotId;
      const int arrowId = scene->ngeom++;
      mjv_initGeom(&scene->geoms[arrowId], mjGEOM_ARROW, geomSize, origin, identity, arrowColor);
      mjv_connector(&scene->geoms[arrowId], mjGEOM_ARROW, 0.006, human, robot);
      // The MuJoCo arrow mesh reaches half of the connector's stored length.
      scene->geoms[arrowId].size[2] *= 2.0f;
      scene->geoms[arrowId].category = mjCAT_DECOR;
      scene->geomorder[arrowId] = arrowId;
    }
  }
  void upload(const mjModel * m, mjrContext * context)
  {
    if(dirty_) { mjr_uploadMesh(m, context, mesh_); dirty_=false; }
  }
};
