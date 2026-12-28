#pragma once

#include <array>
#include <functional>

class SmplLiveInput;

struct SmplLiveEstimate
{
  // Translation followed by 24 joint quaternions in wxyz order.
  std::array<double, 99> pose{};
  std::array<std::array<double, 3>, 24> angular{};
  std::array<double, 3> linear{};
  bool havePose = false;
  bool velocityValid = false;
};

using EstimateSmplLivePose = std::function<SmplLiveEstimate(const SmplLiveInput &, bool)>;
inline constexpr auto smplLiveEstimateKey = "SMPLNLF::EstimateLivePose";
