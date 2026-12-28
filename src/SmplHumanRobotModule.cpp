#include "SmplHumanRobot.h"
#include <mc_rbdyn/RobotModuleMacros.h>

extern "C"
{
ROBOT_MODULE_COMMON("SMPLH")
ROBOT_MODULE_API unsigned int create_args_required() { return 1; }
ROBOT_MODULE_API mc_rbdyn::RobotModule * create(const std::string &)
{
  return mc_mujoco::makeSmplHumanRobot("SMPLH");
}
}
