ENTRY(_start)
SECTIONS {
  .text 0 : { *(.text.init) *(.text*) }
  .rodata : { *(.rodata*) *(.srodata*) }
  .data : { *(.data*) *(.sdata*) }
  __bss_start = .;
  .bss : { *(.sbss*) *(.bss*) *(COMMON) }
  _end = .;
  /DISCARD/ : { *(.note*) *(.comment) *(.eh_frame*) }
}
