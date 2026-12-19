"! <p class="shorttext synchronized" lang="en">LLM Engine - Byte-Pair Encoding Tokenizer</p>
"! Implements BPE tokenization for LLM text processing.
"! Vocabulary and merge rules are provided at construction time
"! and would normally be loaded from the model data.
CLASS zcl_llm_bpe_tokenizer DEFINITION
  PUBLIC
  CREATE PUBLIC.

  PUBLIC SECTION.
    TYPES:
      "! Merge pair: two tokens to combine
      BEGIN OF ty_merge_pair,
        token_a  TYPE string,
        token_b  TYPE string,
        priority TYPE i,
      END OF ty_merge_pair,
      ty_merge_pairs TYPE STANDARD TABLE OF ty_merge_pair WITH EMPTY KEY,

      "! Vocabulary: index → token string
      ty_vocab TYPE STANDARD TABLE OF string WITH EMPTY KEY,

      "! Token ID table
      ty_token_ids TYPE STANDARD TABLE OF i WITH EMPTY KEY.

    TYPES:
      BEGIN OF ty_special_token,
        token TYPE string,
        token_id TYPE i,
      END OF ty_special_token,
      ty_special_tokens TYPE STANDARD TABLE OF ty_special_token WITH EMPTY KEY.

    "! <p class="shorttext synchronized">Constructor</p>
    "! @parameter it_vocab | Vocabulary table (index = token ID)
    "! @parameter it_merges | BPE merge rules ordered by priority
    METHODS constructor
      IMPORTING it_vocab  TYPE ty_vocab
                it_merges TYPE ty_merge_pairs
                iv_byte_level TYPE abap_bool DEFAULT abap_false
                iv_individual_digits TYPE abap_bool DEFAULT abap_false
                it_special_tokens TYPE ty_special_tokens OPTIONAL.

    "! <p class="shorttext synchronized">Encode text to token IDs</p>
    "! Applies BPE merges iteratively until no more merges apply.
    "! @parameter iv_text | Input text
    "! @parameter rt_token_ids | Resulting token ID sequence
    METHODS encode
      IMPORTING iv_text            TYPE string
      RETURNING VALUE(rt_token_ids) TYPE ty_token_ids.

    "! <p class="shorttext synchronized">Decode token IDs to text</p>
    "! @parameter it_token_ids | Token ID sequence
    "! @parameter rv_text | Reconstructed text
    METHODS decode
      IMPORTING it_token_ids    TYPE ty_token_ids
                iv_skip_special_tokens TYPE abap_bool DEFAULT abap_true
      RETURNING VALUE(rv_text) TYPE string.

    "! <p class="shorttext synchronized">Get vocabulary size</p>
    METHODS get_vocab_size
      RETURNING VALUE(rv_size) TYPE i.

  PRIVATE SECTION.
    DATA:
      mt_vocab  TYPE ty_vocab,
      mt_merges TYPE ty_merge_pairs.

    " Reverse lookup: token string → token ID
    TYPES: BEGIN OF ty_vocab_entry,
             token TYPE string,
             token_id TYPE i,
           END OF ty_vocab_entry,
           BEGIN OF ty_byte_entry,
             symbol TYPE string,
             byte TYPE x LENGTH 1,
           END OF ty_byte_entry.
    DATA mt_token_to_id TYPE HASHED TABLE OF ty_vocab_entry WITH UNIQUE KEY token.
    DATA mt_merge_lookup TYPE HASHED TABLE OF ty_merge_pair WITH UNIQUE KEY token_a token_b.
    DATA mt_byte_symbols TYPE STANDARD TABLE OF string WITH EMPTY KEY.
    DATA mt_symbol_bytes TYPE HASHED TABLE OF ty_byte_entry WITH UNIQUE KEY symbol.
    DATA mt_special_tokens TYPE ty_special_tokens.
    DATA mv_byte_level TYPE abap_bool.
    DATA mv_individual_digits TYPE abap_bool.
    DATA mv_word_pattern TYPE string.

    TYPES:
      ty_string_tab TYPE STANDARD TABLE OF string WITH EMPTY KEY.

    "! Build reverse vocab lookup
    METHODS build_reverse_vocab.

    "! Look up token ID for a token string
    "! @parameter iv_token | Token string
    "! @parameter rv_id | Token ID, -1 if not found
    METHODS get_token_id
      IMPORTING iv_token     TYPE string
      RETURNING VALUE(rv_id) TYPE i.

    METHODS encode_ordinary IMPORTING iv_text TYPE string RETURNING VALUE(rt_ids) TYPE ty_token_ids.
    METHODS encode_piece IMPORTING iv_text TYPE string RETURNING VALUE(rt_ids) TYPE ty_token_ids.
    METHODS init_bytes.
    CLASS-METHODS codepoint IMPORTING iv_code TYPE i RETURNING VALUE(rv_text) TYPE string.
    CLASS-METHODS decode_utf8 IMPORTING iv_bytes TYPE xstring RETURNING VALUE(rv_text) TYPE string.

    "! Find the highest-priority merge that applies
    METHODS find_best_merge
      IMPORTING it_tokens         TYPE ty_string_tab
      RETURNING VALUE(rv_pos) TYPE i.

ENDCLASS.


CLASS zcl_llm_bpe_tokenizer IMPLEMENTATION.

  METHOD constructor.
    mt_vocab  = it_vocab.
    mt_merges = it_merges.
    mv_byte_level = iv_byte_level.
    mv_individual_digits = iv_individual_digits.
    mt_special_tokens = it_special_tokens.
    build_reverse_vocab( ).
    LOOP AT mt_merges INTO DATA(ls_merge).
      INSERT ls_merge INTO TABLE mt_merge_lookup.
      ASSERT sy-subrc = 0.
    ENDLOOP.
    LOOP AT mt_special_tokens INTO DATA(ls_special).
      ASSERT ls_special-token IS NOT INITIAL.
      ASSERT get_token_id( ls_special-token ) = ls_special-token_id.
    ENDLOOP.
    IF mv_byte_level = abap_true.
      init_bytes( ).
    ENDIF.
  ENDMETHOD.

  METHOD build_reverse_vocab.
    DATA(lv_idx) = 0.
    LOOP AT mt_vocab INTO DATA(lv_token).
      INSERT VALUE #( token = lv_token token_id = lv_idx ) INTO TABLE mt_token_to_id.
      ASSERT sy-subrc = 0.
      lv_idx = lv_idx + 1.
    ENDLOOP.
  ENDMETHOD.

  METHOD get_token_id.
    rv_id = -1.
    READ TABLE mt_token_to_id INTO DATA(ls_entry) WITH TABLE KEY token = iv_token.
    IF sy-subrc = 0.
      rv_id = ls_entry-token_id.
    ENDIF.
  ENDMETHOD.

  METHOD encode.
    DATA(lv_remaining) = iv_text.
    WHILE lv_remaining IS NOT INITIAL.
      DATA(lv_best_offset) = -1.
      DATA lv_best_token TYPE ty_special_token.
      LOOP AT mt_special_tokens INTO DATA(ls_special).
        FIND FIRST OCCURRENCE OF ls_special-token IN lv_remaining MATCH OFFSET DATA(lv_offset).
        IF sy-subrc = 0 AND ( lv_best_offset < 0 OR lv_offset < lv_best_offset
           OR ( lv_offset = lv_best_offset AND strlen( ls_special-token ) > strlen( lv_best_token-token ) ) ).
          lv_best_offset = lv_offset.
          lv_best_token = ls_special.
        ENDIF.
      ENDLOOP.
      IF lv_best_offset < 0.
        DATA(lt_ids) = encode_ordinary( lv_remaining ).
        APPEND LINES OF lt_ids TO rt_token_ids.
        EXIT.
      ENDIF.
      IF lv_best_offset > 0.
        lt_ids = encode_ordinary( substring( val = lv_remaining len = lv_best_offset ) ).
        APPEND LINES OF lt_ids TO rt_token_ids.
      ENDIF.
      APPEND lv_best_token-token_id TO rt_token_ids.
      DATA(lv_after) = lv_best_offset + strlen( lv_best_token-token ).
      lv_remaining = lv_remaining+lv_after.
    ENDWHILE.
  ENDMETHOD.

  METHOD encode_ordinary.
    IF mv_byte_level = abap_false.
      rt_ids = encode_piece( iv_text ).
      RETURN.
    ENDIF.
    DATA lt_digit_parts TYPE ty_string_tab.
    IF mv_individual_digits = abap_true.
      FIND ALL OCCURRENCES OF PCRE `\p{N}|[^\p{N}]+` IN iv_text RESULTS DATA(lt_digits).
      LOOP AT lt_digits INTO DATA(ls_digit).
        APPEND substring( val = iv_text off = ls_digit-offset len = ls_digit-length ) TO lt_digit_parts.
      ENDLOOP.
    ELSE.
      APPEND iv_text TO lt_digit_parts.
    ENDIF.
    LOOP AT lt_digit_parts INTO DATA(lv_part).
      FIND ALL OCCURRENCES OF PCRE mv_word_pattern IN lv_part RESULTS DATA(lt_words).
      LOOP AT lt_words INTO DATA(ls_word).
        DATA(lt_ids) = encode_piece( substring( val = lv_part off = ls_word-offset len = ls_word-length ) ).
        APPEND LINES OF lt_ids TO rt_ids.
      ENDLOOP.
    ENDLOOP.
  ENDMETHOD.

  METHOD encode_piece.
    "--------------------------------------------------------------------
    " BPE Encoding Algorithm:
    " 1. Split text into individual characters (initial tokens)
    " 2. Iteratively find the highest-priority merge pair
    " 3. Merge adjacent tokens matching the pair
    " 4. Repeat until no more merges apply
    " 5. Map final token strings to IDs
    "--------------------------------------------------------------------

    " Step 1: Character-level tokenization
    DATA(lt_tokens) = VALUE ty_string_tab( ).
    IF mv_byte_level = abap_true.
      DATA(lv_bytes) = cl_abap_codepage=>convert_to( source = iv_text ).
      DATA lv_byte_index TYPE i.
      DO xstrlen( lv_bytes ) TIMES.
        DATA(lv_byte_pos) = sy-index - 1.
        lv_byte_index = CONV i( lv_bytes+lv_byte_pos(1) ) + 1.
        DATA(lv_symbol) = mt_byte_symbols[ lv_byte_index ].
        " SmolLM2 has no unk token/byte fallback; absent base symbols are dropped.
        IF get_token_id( lv_symbol ) >= 0.
          APPEND lv_symbol TO lt_tokens.
        ENDIF.
      ENDDO.
    ELSE.
      DATA(lv_len) = strlen( iv_text ).
      DATA(lv_pos) = 0.
      WHILE lv_pos < lv_len.
        APPEND iv_text+lv_pos(1) TO lt_tokens.
        lv_pos = lv_pos + 1.
      ENDWHILE.
    ENDIF.

    " Step 2: Iterative BPE merges
    DO.
      DATA(lv_merge_pos) = find_best_merge( lt_tokens ).
      IF lv_merge_pos = 0.
        EXIT. " No more merges apply
      ENDIF.

      " Apply the merge: combine tokens at lv_merge_pos and lv_merge_pos+1
      DATA(lv_merged) = lt_tokens[ lv_merge_pos ] && lt_tokens[ lv_merge_pos + 1 ].
      lt_tokens[ lv_merge_pos ] = lv_merged.
      DELETE lt_tokens INDEX lv_merge_pos + 1.
    ENDDO.

    " Step 3: Map to token IDs
    LOOP AT lt_tokens INTO DATA(lv_token).
      DATA(lv_id) = get_token_id( lv_token ).
      IF lv_id >= 0.
        APPEND lv_id TO rt_ids.
      ELSE.
        " Unknown token — map to 0 (usually <unk>)
        ASSERT mv_byte_level = abap_false.
        APPEND 0 TO rt_ids.
      ENDIF.
    ENDLOOP.
  ENDMETHOD.

  METHOD find_best_merge.
    rv_pos = 0.
    DATA(lv_best_priority) = 999999999.

    " Check all adjacent pairs against merge rules
    DATA(lv_num_tokens) = lines( it_tokens ).
    DATA(lv_i) = 1.

    WHILE lv_i < lv_num_tokens.
      DATA(lv_a) = it_tokens[ lv_i ].
      DATA(lv_b) = it_tokens[ lv_i + 1 ].

      READ TABLE mt_merge_lookup INTO DATA(ls_merge) WITH TABLE KEY token_a = lv_a token_b = lv_b.
      IF sy-subrc = 0 AND ls_merge-priority < lv_best_priority.
        lv_best_priority = ls_merge-priority.
        rv_pos = lv_i.
      ENDIF.

      lv_i = lv_i + 1.
    ENDWHILE.
  ENDMETHOD.

  METHOD decode.
    rv_text = ``.
    DATA lv_bytes TYPE xstring.
    LOOP AT it_token_ids INTO DATA(lv_id).
      IF iv_skip_special_tokens = abap_true.
        READ TABLE mt_special_tokens TRANSPORTING NO FIELDS WITH KEY token_id = lv_id.
        IF sy-subrc = 0.
          CONTINUE.
        ENDIF.
      ENDIF.
      " Token IDs are 0-based, table is 1-based
      DATA(lv_table_idx) = lv_id + 1.
      IF lv_table_idx > 0 AND lv_table_idx <= lines( mt_vocab ).
        DATA(lv_token) = mt_vocab[ lv_table_idx ].
        IF mv_byte_level = abap_false.
          rv_text = rv_text && lv_token.
          CONTINUE.
        ENDIF.
        DATA lv_token_bytes TYPE xstring.
        CLEAR lv_token_bytes.
        DO strlen( lv_token ) TIMES.
          DATA(lv_pos) = sy-index - 1.
          READ TABLE mt_symbol_bytes INTO DATA(ls_byte) WITH TABLE KEY symbol = lv_token+lv_pos(1).
          IF sy-subrc <> 0.
            lv_token_bytes = cl_abap_codepage=>convert_to( source = lv_token ).
            EXIT.
          ENDIF.
          CONCATENATE lv_token_bytes ls_byte-byte INTO lv_token_bytes IN BYTE MODE.
        ENDDO.
        CONCATENATE lv_bytes lv_token_bytes INTO lv_bytes IN BYTE MODE.
      ENDIF.
    ENDLOOP.
    IF mv_byte_level = abap_true.
      rv_text = decode_utf8( lv_bytes ).
    ENDIF.
  ENDMETHOD.

  METHOD init_bytes.
    DATA lv_extra TYPE i.
    DO 256 TIMES.
      DATA(lv_byte) = sy-index - 1.
      DATA(lv_code) = lv_byte.
      IF NOT ( ( lv_byte >= 33 AND lv_byte <= 126 ) OR ( lv_byte >= 161 AND lv_byte <= 172 )
               OR lv_byte >= 174 ).
        lv_code = 256 + lv_extra.
        lv_extra = lv_extra + 1.
      ENDIF.
      DATA(lv_symbol) = codepoint( lv_code ).
      APPEND lv_symbol TO mt_byte_symbols.
      INSERT VALUE #( symbol = lv_symbol byte = CONV x( lv_byte ) ) INTO TABLE mt_symbol_bytes.
    ENDDO.
    " Unicode White_Space, explicitly shared by PCRE and the local JS runtime.
    DATA(lv_space) = codepoint( 9 ) && '-' && codepoint( 13 ) && ` `
      && codepoint( 133 ) && codepoint( 160 ) && codepoint( 5760 )
      && codepoint( 8192 ) && '-' && codepoint( 8202 ) && codepoint( 8232 )
      && codepoint( 8233 ) && codepoint( 8239 ) && codepoint( 8287 ) && codepoint( 12288 ).
    mv_word_pattern = `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^`
      && lv_space && `\p{L}\p{N}]+|[` && lv_space && `]+(?![^` && lv_space && `])|[` && lv_space && `]+`.
  ENDMETHOD.

  METHOD codepoint.
    DATA lv_char TYPE c LENGTH 2.
    IF iv_code < 65536.
      lv_char = cl_abap_conv_in_ce=>uccp( iv_code ).
      CONCATENATE `` lv_char(1) INTO rv_text RESPECTING BLANKS.
    ELSE.
      DATA(lv_value) = iv_code - 65536.
      lv_char = cl_abap_conv_in_ce=>uccp( 55296 + lv_value DIV 1024 ).
      CONCATENATE `` lv_char(1) INTO rv_text RESPECTING BLANKS.
      lv_char = cl_abap_conv_in_ce=>uccp( 56320 + lv_value MOD 1024 ).
      CONCATENATE rv_text lv_char(1) INTO rv_text RESPECTING BLANKS.
    ENDIF.
  ENDMETHOD.

  METHOD decode_utf8.
    DATA lv_pos TYPE i.
    DATA(lv_size) = xstrlen( iv_bytes ).
    DATA(lv_replacement) = codepoint( 65533 ).
    WHILE lv_pos < lv_size.
      DATA(lv_lead) = CONV i( iv_bytes+lv_pos(1) ).
      IF lv_lead < 128.
        rv_text = rv_text && codepoint( lv_lead ).
        lv_pos = lv_pos + 1.
        CONTINUE.
      ENDIF.
      DATA lv_need TYPE i.
      DATA lv_code TYPE i.
      DATA(lv_min_second) = 128.
      DATA(lv_max_second) = 191.
      CLEAR lv_need.
      IF lv_lead >= 194 AND lv_lead <= 223.
        lv_need = 2.
        lv_code = lv_lead - 192.
      ELSEIF lv_lead >= 224 AND lv_lead <= 239.
        lv_need = 3.
        lv_code = lv_lead - 224.
        IF lv_lead = 224. lv_min_second = 160. ENDIF.
        IF lv_lead = 237. lv_max_second = 159. ENDIF.
      ELSEIF lv_lead >= 240 AND lv_lead <= 244.
        lv_need = 4.
        lv_code = lv_lead - 240.
        IF lv_lead = 240. lv_min_second = 144. ENDIF.
        IF lv_lead = 244. lv_max_second = 143. ENDIF.
      ENDIF.
      DATA(lv_consumed) = 1.
      DATA(lv_valid) = xsdbool( lv_need > 0 ).
      WHILE lv_consumed < lv_need.
        DATA(lv_next_pos) = lv_pos + lv_consumed.
        IF lv_next_pos >= lv_size.
          lv_valid = abap_false.
          EXIT.
        ENDIF.
        DATA(lv_next) = CONV i( iv_bytes+lv_next_pos(1) ).
        IF lv_next < 128 OR lv_next > 191 OR ( lv_consumed = 1 AND
          ( lv_next < lv_min_second OR lv_next > lv_max_second ) ).
          lv_valid = abap_false.
          EXIT.
        ENDIF.
        lv_code = lv_code * 64 + lv_next - 128.
        lv_consumed = lv_consumed + 1.
      ENDWHILE.
      IF lv_valid = abap_true.
        rv_text = rv_text && codepoint( lv_code ).
      ELSE.
        rv_text = rv_text && lv_replacement.
      ENDIF.
      lv_pos = lv_pos + lv_consumed.
    ENDWHILE.
  ENDMETHOD.

  METHOD get_vocab_size.
    rv_size = lines( mt_vocab ).
  ENDMETHOD.

ENDCLASS.
