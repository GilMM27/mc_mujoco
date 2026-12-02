#pragma once

#include <mc_rbdyn/RobotLoader.h>
#include <mc_rbdyn/RobotModule.h>
#include <mujoco/mujoco.h>
#include <sch/S_Object/S_Capsule.h>

#include <filesystem>
#include <memory>
#include <stdexcept>

namespace mc_mujoco
{
inline mc_rbdyn::RobotModule * makeSmplHumanRobot(const std::string & name)
{
  const char * cache = std::getenv("SMPLH_CACHE");
  if(!cache) { throw std::runtime_error("The SMPLH robot requires SMPLH_CACHE"); }
  std::filesystem::path path(cache);
  if(path.filename() == "smplh_cache.bin") { path = path.parent_path(); }
  char error[1024]{};
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
      mj_loadXML((path / "human.xml").c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
  if(!model) { throw std::runtime_error(std::string("Cannot load SMPLH skeleton: ") + error); }

  rbd::parsers::ParserResult result;
  std::vector<std::string> names(model->nbody);
  size_t count = 0;
  for(int i = 0; i < 52; ++i)
  {
    const std::string body = "smplh_body_" + std::to_string(i);
    const int id = mj_name2id(model.get(), mjOBJ_BODY, body.c_str());
    if(id < 0) { break; }
    if(model->body_jntnum[id] != 1) { throw std::runtime_error("Invalid SMPLH body: " + body); }
    const int joint = model->body_jntadr[id];
    if(model->jnt_type[joint] != (i == 0 ? mjJNT_FREE : mjJNT_BALL))
    {
      throw std::runtime_error("Invalid SMPLH joint type: " + body);
    }
    result.mbg.addBody(rbd::Body(0.01, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity() * 0.0001, body));
    names[id] = body;
    if(i != 0)
    {
      const auto & parent = names[model->body_parentid[id]];
      if(parent.empty()) { throw std::runtime_error("Invalid SMPLH parent: " + body); }
      const std::string jointName = mj_id2name(model.get(), mjOBJ_JOINT, joint);
      result.mbg.addJoint(rbd::Joint(rbd::Joint::Spherical, true, jointName));
      result.mbg.linkBodies(parent, sva::PTransformd(Eigen::Vector3d(Eigen::Map<const Eigen::Vector3d>(
                                        model->body_pos + 3 * id))),
                            body, sva::PTransformd::Identity(), jointName);
    }
    ++count;
  }
  if(count != 24 && count != 52) { throw std::runtime_error("Expected 24 or 52 SMPLH bodies"); }
  result.mb = result.mbg.makeMultiBody("smplh_body_0", false);
  result.mbc = rbd::MultiBodyConfig(result.mb);
  result.mbc.zero(result.mb);
  struct Module : mc_rbdyn::RobotModule
  {
    Module(const std::string & name, const rbd::parsers::ParserResult & result, const mjModel & model) : RobotModule(name, result)
    {
      const std::string prefix = "smpl_capsule_";
      for(int i = 0; i < model.ngeom; ++i)
      {
        const char * rawName = mj_id2name(&model, mjOBJ_GEOM, i);
        if(!rawName) { continue; }
        const std::string geom(rawName);
        if(geom.compare(0, prefix.size(), prefix) != 0) { continue; }
        const char * body = mj_id2name(&model, mjOBJ_BODY, model.geom_bodyid[i]);
        const auto * size = model.geom_size + 3 * i;
        if(!body || model.geom_type[i] != mjGEOM_CAPSULE || !(size[0] > 0) || !(size[1] >= 0))
        {
          throw std::runtime_error("Invalid SMPL collision capsule " + geom);
        }
        const auto * q = model.geom_quat + 4 * i;
        const Eigen::Quaterniond rotation(q[0], q[1], q[2], q[3]);
        const std::string region = geom.substr(prefix.size());
        _collisionObjects.emplace(region, std::make_pair(body, std::make_shared<sch::S_Capsule>(
            sch::Point3(0., 0., -size[1]), sch::Point3(0., 0., size[1]), size[0])));
        _collisionTransforms.emplace(region, sva::PTransformd(rotation.conjugate(),
            Eigen::Vector3d(Eigen::Map<const Eigen::Vector3d>(model.geom_pos + 3 * i))));
      }
      _frames.emplace_back("pelvis", "smplh_body_0", sva::PTransformd::Identity());
    }
  };
  return new Module(name, result, *model);
}
}
