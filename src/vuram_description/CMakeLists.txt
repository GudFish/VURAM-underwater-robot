cmake_minimum_required(VERSION 3.0.2)
project(vuram_description)

## Find catkin macros and libraries
find_package(catkin REQUIRED)

## catkin_package: registers the package so rospack / $(find vuram_description)
## resolves in both the source workspace and the install space.
catkin_package()
install(DIRECTORY urdf meshes DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
