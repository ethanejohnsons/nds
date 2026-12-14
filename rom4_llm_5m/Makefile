# SPDX-License-Identifier: CC0-1.0
export BLOCKSDS ?= /opt/wonderful/thirdparty/blocksds/core
export BLOCKSDSEXT ?= /opt/wonderful/thirdparty/blocksds/external
export WONDERFUL_TOOLCHAIN ?= /opt/wonderful

NAME := ds_llm_5m
GAME_TITLE := DS 5M LLM RAM
GAME_SUBTITLE := SimpleStories 5M In-RAM
GAME_AUTHOR := NDS Toolkit

SOURCEDIRS := source
INCLUDEDIRS := ../common
BINDIRS := data

ARM7ELF := $(BLOCKSDS)/sys/default_arm7/arm7.elf
LIBS := -lnds9 -lm
LIBDIRS := $(BLOCKSDS)/libs/libnds

CFLAGS += -O3

include $(BLOCKSDS)/sys/default_makefiles/rom_arm9/Makefile
