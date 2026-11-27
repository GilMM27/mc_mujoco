#pragma once
#include "DistanceCore.h"
#include <mujoco/mujoco.h>
namespace human_capsules {
struct SimulationBodyGeometry {RobotGeometry geometry;Eigen::Isometry3d body_from_geometry=Eigen::Isometry3d::Identity();};
inline std::vector<RobotGeometry> simulationSnapshot(const mjModel *model,const mjData *data,const std::vector<SimulationBodyGeometry> &profile) {
 std::vector<RobotGeometry> output;
 for(const auto &entry:profile) {
  auto geometry=entry.geometry;const int id=mj_name2id(model,mjOBJ_BODY,geometry.body.c_str());
  if(id<0)throw std::runtime_error("missing simulation body: "+geometry.body);
  Eigen::Isometry3d world_from_body=Eigen::Isometry3d::Identity();
  world_from_body.linear()=Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(data->xmat+9*id);
  world_from_body.translation()=Eigen::Map<const Eigen::Vector3d>(data->xpos+3*id);
  geometry.world=world_from_body*entry.body_from_geometry;output.push_back(std::move(geometry));
 }
 return output;
}
}
