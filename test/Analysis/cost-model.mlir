// RUN: python3 %S/cost_model_check.py tileflow-opt %S/../../bench/machine_small.json %s
//
// Traffic of matmuls that do and do not fit the last-level cache, and rejection
// of a schedule whose promoted tiles exceed the scratchpad.

func.func @fits_untiled(%a: tensor<512x512xf32>, %b: tensor<512x512xf32>)
    -> tensor<512x512xf32> {
  %0 = tileflow.matmul %a, %b {
    schedule = #tileflow.schedule<tiles = [512, 512, 512], order = [0, 1, 2],
                                  unroll = 1, promote = [], target = "cpu">
  } : tensor<512x512xf32>, tensor<512x512xf32> -> tensor<512x512xf32>
  return %0 : tensor<512x512xf32>
}

func.func @fits_tiled(%a: tensor<512x512xf32>, %b: tensor<512x512xf32>)
    -> tensor<512x512xf32> {
  %0 = tileflow.matmul %a, %b {
    schedule = #tileflow.schedule<tiles = [32, 32, 32], order = [0, 1, 2],
                                  unroll = 1, promote = [], target = "cpu">
  } : tensor<512x512xf32>, tensor<512x512xf32> -> tensor<512x512xf32>
  return %0 : tensor<512x512xf32>
}

func.func @untiled(%a: tensor<1024x1024xf32>, %b: tensor<1024x1024xf32>)
    -> tensor<1024x1024xf32> {
  %0 = tileflow.matmul %a, %b {
    schedule = #tileflow.schedule<tiles = [1024, 1024, 1024], order = [0, 1, 2],
                                  unroll = 1, promote = [], target = "cpu">
  } : tensor<1024x1024xf32>, tensor<1024x1024xf32> -> tensor<1024x1024xf32>
  return %0 : tensor<1024x1024xf32>
}

func.func @tiled(%a: tensor<1024x1024xf32>, %b: tensor<1024x1024xf32>)
    -> tensor<1024x1024xf32> {
  %0 = tileflow.matmul %a, %b {
    schedule = #tileflow.schedule<tiles = [64, 64, 64], order = [0, 1, 2],
                                  unroll = 1, promote = [], target = "cpu">
  } : tensor<1024x1024xf32>, tensor<1024x1024xf32> -> tensor<1024x1024xf32>
  return %0 : tensor<1024x1024xf32>
}

func.func @over_capacity(%a: tensor<1024x1024xf32>, %b: tensor<1024x1024xf32>)
    -> tensor<1024x1024xf32> {
  %0 = tileflow.matmul %a, %b {
    schedule = #tileflow.schedule<tiles = [256, 256, 256], order = [0, 1, 2],
                                  unroll = 1, promote = ["A", "B"], target = "cpu">
  } : tensor<1024x1024xf32>, tensor<1024x1024xf32> -> tensor<1024x1024xf32>
  return %0 : tensor<1024x1024xf32>
}
