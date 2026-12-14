# SPDX-License-Identifier: CC0-1.0
export BLOCKSDS ?= /opt/wonderful/thirdparty/blocksds/core
export BLOCKSDSEXT ?= /opt/wonderful/thirdparty/blocksds/external
export WONDERFUL_TOOLCHAIN ?= /opt/wonderful

NAME := ds_tiny_llm
GAME_TITLE := DS 15M LLM
GAME_SUBTITLE := Offline 15M Q4 AI
GAME_AUTHOR := NDS Toolkit

SOURCEDIRS := source
INCLUDEDIRS := ../common

ARM7ELF := $(BLOCKSDS)/sys/default_arm7/arm7.elf
LIBS := -lnds9 -lm
LIBDIRS := $(BLOCKSDS)/libs/libnds

CFLAGS += -O3

include $(BLOCKSDS)/sys/default_makefiles/rom_arm9/Makefile
