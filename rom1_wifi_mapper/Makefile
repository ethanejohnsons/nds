# SPDX-License-Identifier: CC0-1.0
export BLOCKSDS ?= /opt/wonderful/thirdparty/blocksds/core
export BLOCKSDSEXT ?= /opt/wonderful/thirdparty/blocksds/external
export WONDERFUL_TOOLCHAIN ?= /opt/wonderful

NAME := wifi_mapper
GAME_TITLE := WiFi Heatmap DS
GAME_SUBTITLE := Analyzer + Fingerprinter
GAME_AUTHOR := NDS Toolkit

SOURCEDIRS := source
INCLUDEDIRS := ../common

ARM7ELF := $(BLOCKSDS)/sys/default_arm7/arm7.elf
LIBS := -ldswifi9 -lnds9 -lm
LIBDIRS := $(BLOCKSDS)/libs/dswifi $(BLOCKSDS)/libs/libnds

include $(BLOCKSDS)/sys/default_makefiles/rom_arm9/Makefile
