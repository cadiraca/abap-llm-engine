CLASS ltcl_bpe DEFINITION FINAL FOR TESTING DURATION SHORT RISK LEVEL HARMLESS.
  PRIVATE SECTION.
    METHODS fixture RETURNING VALUE(ro_tokenizer) TYPE REF TO zcl_llm_bpe_tokenizer.
    METHODS leading_whitespace FOR TESTING.
    METHODS individual_digits FOR TESTING.
    METHODS unicode_byte_roundtrip FOR TESTING.
    METHODS special_token_policy FOR TESTING.
    METHODS incomplete_utf8 FOR TESTING.
    METHODS legacy_character_mode FOR TESTING.
ENDCLASS.

CLASS ltcl_bpe IMPLEMENTATION.
  METHOD fixture.
    ro_tokenizer = NEW #(
      it_vocab = VALUE #( ( `<s>` ) ( `H` ) ( `e` ) ( `l` ) ( `o` )
        ( `He` ) ( `Hel` ) ( `Hell` ) ( `Hello` ) ( `Ġ` ) ( `ĠHello` )
        ( `1` ) ( `2` ) ( `3` ) ( `12` ) ( `Ã` ) ( `©` ) ( `Ã©` )
        ( `ð` ) ( `Ł` ) ( `ĺ` ) ( `Ģ` ) )
      it_merges = VALUE #( ( token_a = `H` token_b = `e` priority = 0 )
        ( token_a = `He` token_b = `l` priority = 1 )
        ( token_a = `Hel` token_b = `l` priority = 2 )
        ( token_a = `Hell` token_b = `o` priority = 3 )
        ( token_a = `Ġ` token_b = `Hello` priority = 4 )
        ( token_a = `1` token_b = `2` priority = 5 )
        ( token_a = `Ã` token_b = `©` priority = 6 ) )
      iv_byte_level = abap_true iv_individual_digits = abap_true
      it_special_tokens = VALUE #( ( token = `<s>` token_id = 0 ) ) ).
  ENDMETHOD.

  METHOD leading_whitespace.
    DATA(lo_tokenizer) = fixture( ).
    DATA(lt_ids) = lo_tokenizer->encode( `  Hello` ).
    cl_abap_unit_assert=>assert_equals(
      act = lt_ids exp = VALUE zcl_llm_bpe_tokenizer=>ty_token_ids( ( 9 ) ( 10 ) ) ).
    cl_abap_unit_assert=>assert_equals( act = lo_tokenizer->decode( lt_ids ) exp = `  Hello` ).
  ENDMETHOD.

  METHOD individual_digits.
    DATA(lo_tokenizer) = fixture( ).
    cl_abap_unit_assert=>assert_equals( act = lo_tokenizer->encode( ` 123` )
      exp = VALUE zcl_llm_bpe_tokenizer=>ty_token_ids( ( 9 ) ( 11 ) ( 12 ) ( 13 ) ) ).
  ENDMETHOD.

  METHOD unicode_byte_roundtrip.
    DATA(lo_tokenizer) = fixture( ).
    DATA(lt_ids) = lo_tokenizer->encode( `é 😀` ).
    cl_abap_unit_assert=>assert_equals( act = lt_ids
      exp = VALUE zcl_llm_bpe_tokenizer=>ty_token_ids( ( 17 ) ( 9 ) ( 18 ) ( 19 ) ( 20 ) ( 21 ) ) ).
    cl_abap_unit_assert=>assert_equals( act = lo_tokenizer->decode( lt_ids ) exp = `é 😀` ).
  ENDMETHOD.

  METHOD special_token_policy.
    DATA(lo_tokenizer) = fixture( ).
    DATA(lt_ids) = lo_tokenizer->encode( `<s>Hello<s>` ).
    cl_abap_unit_assert=>assert_equals( act = lt_ids
      exp = VALUE zcl_llm_bpe_tokenizer=>ty_token_ids( ( 0 ) ( 8 ) ( 0 ) ) ).
    cl_abap_unit_assert=>assert_equals( act = lo_tokenizer->decode( lt_ids ) exp = `Hello` ).
    cl_abap_unit_assert=>assert_equals(
      act = lo_tokenizer->decode( it_token_ids = lt_ids iv_skip_special_tokens = abap_false )
      exp = `<s>Hello<s>` ).
  ENDMETHOD.

  METHOD incomplete_utf8.
    DATA(lo_tokenizer) = fixture( ).
    cl_abap_unit_assert=>assert_equals(
      act = lo_tokenizer->decode( VALUE #( ( 15 ) ) ) exp = `�` ).
    DATA(lt_ids) = VALUE zcl_llm_bpe_tokenizer=>ty_token_ids( ( 15 ) ( 0 ) ( 16 ) ).
    cl_abap_unit_assert=>assert_equals( act = lo_tokenizer->decode( lt_ids ) exp = `é` ).
    cl_abap_unit_assert=>assert_equals(
      act = lo_tokenizer->decode( it_token_ids = lt_ids iv_skip_special_tokens = abap_false )
      exp = `�<s>�` ).
  ENDMETHOD.

  METHOD legacy_character_mode.
    DATA(lo_tokenizer) = NEW zcl_llm_bpe_tokenizer(
      it_vocab = VALUE #( ( `h` ) ( `i` ) ( `hi` ) )
      it_merges = VALUE #( ( token_a = `h` token_b = `i` priority = 0 ) ) ).
    cl_abap_unit_assert=>assert_equals( act = lo_tokenizer->encode( `hi` )
      exp = VALUE zcl_llm_bpe_tokenizer=>ty_token_ids( ( 2 ) ) ).
    cl_abap_unit_assert=>assert_equals( act = lo_tokenizer->decode( VALUE #( ( 2 ) ) ) exp = `hi` ).
  ENDMETHOD.
ENDCLASS.
