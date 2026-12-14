# SPDX-License-Identifier: CC0-1.0
export BLOCKSDS ?= /opt/wonderful/thirdparty/blocksds/core
export BLOCKSDSEXT ?= /opt/wonderful/thirdparty/blocksds/external
export WONDERFUL_TOOLCHAIN ?= /opt/wonderful

NAME := ds_doodle_ai
GAME_TITLE := DS Doodle AI
GAME_SUBTITLE := QuickDraw 16-Class CNN
GAME_AUTHOR := NDS Toolkit

SOURCEDIRS := source
INCLUDEDIRS := ../common
BINDIRS := data

ARM7ELF := $(BLOCKSDS)/sys/default_arm7/arm7.elf
LIBS := -lnds9 -lm
LIBDIRS := $(BLOCKSDS)/libs/libnds

CFLAGS += -O3

include $(BLOCKSDS)/sys/default_makefiles/rom_arm9/Makefile
