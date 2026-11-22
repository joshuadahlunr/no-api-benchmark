# cmake -DINPUT=<file> -DOUTPUT=<header> -DSYMBOL=<name> -P embed.cmake
file(READ "${INPUT}" hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
file(WRITE "${OUTPUT}" "#pragma once\n// Generated from ${INPUT}; do not edit\nalignas(4) static const unsigned char ${SYMBOL}[] = {${bytes}};\n")
