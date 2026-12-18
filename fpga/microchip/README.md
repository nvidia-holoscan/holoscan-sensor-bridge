#PolarFire Ethernet Sensor Bridge Build

## Steps

1. Update **build.sh**
   "microchip/mpf200-eth-sensor-bridge/build/build.sh"
   1. LIBERO_PATH to the Libero Tool installation path
   1. LM_LICENSE_FILE to the license installation path

   merge_files.pl will flatten the HSB IP into single file, NV_HSB_IP_flat.sv
   Last line will run Libero in tcl mode and run the "script.tcl"

1. Run Build Flow
   1. cd microchip/mpf200-eth-sensor-bridge/build
   1. sh build.sh

   It will generate a project "PF_HSB", in a folder with the same name 
