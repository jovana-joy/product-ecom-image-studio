#!/usr/bin/env bash
set -euo pipefail
# skill-up script judge: verify all 68 locked v0.3 (name, gate, kind) tuples, G1..G7 breakdown, and runtime gate_config_sha256
REPORT_FILE="${1:-matrix_report.json}"
if [[ ! -f "$REPORT_FILE" ]]; then
  echo "FAIL: $REPORT_FILE missing in workspace"
  exit 1
fi
python3 - "$REPORT_FILE" <<'PY'
import json, sys

EXPECTED_TUPLES = [
    ("doctor_environment_and_sharma34", "DOCTOR", "pos"),
    ("pinned_font_sha256_tamper_rejected_exit_2", "DOCTOR", "neg"),
    ("workspace_init_creates_backup_and_2folder_process_dir", "INIT", "pos"),
    ("compose_before_intake_blocked_exit_2", "G1", "neg"),
    ("missing_similarity_column_returns_exit_2", "G1", "neg"),
    ("empty_forbid_list_returns_exit_2", "G1", "neg"),
    ("valid_brief_intake_passes", "G1", "pos"),
    ("first_pre_master_register_passes_after_503", "G1", "pos"),
    ("second_pre_master_register_and_resume_bypass_both_blocked_exit_1", "G1", "neg"),
    ("compose_bilingual_cjk_svg_and_psd_pixel_exact", "G3", "pos"),
    ("process_dir_auto_archives_01_plates_and_02_rounds", "E08", "pos"),
    ("process_dir_03_04_nested_and_mask_pollution_all_blocked_exit_1", "E08", "neg"),
    ("process_dir_fake_image_binary_mask_disguise_and_unregistered_provenance_blocked", "E08", "neg"),
    ("uncovered_unicode_glyph_rejected_exit_2", "L4_CMAP", "neg"),
    ("valid_same_colorway_sources_pass", "G2", "pos"),
    ("over_5_prompt_sources_blocked", "G2", "neg"),
    ("sneaked_liner_via_product_source_id_blocked", "G2", "neg"),
    ("macro_5x_in_non_macro_prompt_blocked", "G2", "neg"),
    ("locked_copy_in_handoff_brief_blocked", "G3", "neg"),
    ("l4_svg_extracted_text_mismatch_blocked", "G3", "neg"),
    ("pure_white_delta_e00_fft_silent_pass", "G4", "pos"),
    ("impure_white_outer_border_blocked", "G4", "neg"),
    ("fft_weave_column_mismatch_blocked", "G4", "neg"),
    ("explicit_manual_signoff_mode_still_blocks_unsigned", "G4", "neg"),
    ("silent_export_passes_without_4_signoffs_and_locks_customer_filename", "E11", "pos"),
    ("export_internal_tag_leak_customer_flag_bypass_and_card_override_all_blocked", "E11", "neg"),
    ("reintake_lock_immutability_uppercase_tag_and_import_baseline_png_lock_enforced", "E11", "neg"),
    ("overwrite_locked_approved_shot_blocked", "G5", "neg"),
    ("cross_shot_overwrite_of_locked_target_blocked", "G5", "neg"),
    ("unlock_with_blank_reason_rejected", "G5", "neg"),
    ("explicit_unlock_and_both_png_psd_backups_in_beifen_dir", "G5", "pos"),
    ("symlink_output_target_blocked_before_resolve", "G5", "neg"),
    ("output_path_inside_protected_backup_dir_blocked", "G5", "neg"),
    ("ps_finished_file_direct_passthrough_export", "E11", "pos"),
    ("mode_a_copy_revision_recomputes_psd_l1_l2_l3_hashes", "G6", "pos"),
    ("code_painted_3d_lighting_and_l3_mask_ao_both_blocked", "E10", "neg"),
    ("mode_b_and_c_pre_staging_redline_block_legacy_signoff_and_cross_issue_reuse", "G6", "neg"),
    ("mode_c_rejects_partial_mode_b_redline_no_premature_rev_card_and_passes_with_full_canvas_redline", "G6", "pos"),
    ("mode_b_with_confirmed_redline_zero_outside_bleed", "G6", "pos"),
    ("outside_mask_pixel_bleed_caught_against_immutable_parent_psd", "G6", "neg"),
    ("revise_2_round_stop_loss_blocks_rotated_issue_id_preserves_psd_and_catches_r2_gate_fail", "E10", "neg"),
    ("stop_loss_catches_quarter_submask_shrink_r2_v2_blur_hold_and_isolates_per_issue_handoff_psd", "E10", "neg"),
    ("threshold_tampering_invalidates_gate_config_sha256", "G6", "neg"),
    ("psd_layer_tree_inspection_and_true_separated_layer_reuse_preserved_after_revision", "E07", "pos"),
    ("psd_import_hiding_l3_patch_reveals_clean_pre_patch_l2_product_pixels", "E07", "pos"),
    ("excel_bidirectional_brief_triage_exact_match_retry_and_multishot_receipt_pass", "XLSX", "pos"),
    ("excel_lossless_brief_roundtrip_cross_issue_isolation_unbound_reject_and_full_backup_rollback", "XLSX", "pos"),
    ("excel_formula_error_value_rejected_exit_2", "XLSX", "neg"),
    ("second_consecutive_503_suspends_exit_3_zero_quota_burn", "G7", "neg"),
    ("resume_blocked_when_process_dir_has_04_pollution", "E08", "neg"),
    ("resume_register_without_file_rejected_exit_2", "G7", "neg"),
    ("resume_without_checkpoint_rejected_exit_2", "G7", "neg"),
    ("idempotent_resume_recovers_and_prevents_double_count", "G7", "pos"),
    ("interrupted_checkpoint_resume_attempt_id_prevents_double_count", "G7", "pos"),
    ("pitch_below_3px_auto_disables_l3", "L3_MOIRE", "pos"),
    ("projective_pinched_quad_below_3px_auto_disables_l3", "L3_JACOBIAN", "pos"),
    ("scene_plate_role_via_raw_source_register_blocked", "G1", "neg"),
    ("unknown_verify_gate_name_rejected_exit_2", "VERIFY", "neg"),
    ("truncated_ledger_blocks_subsequent_append", "LEDGER", "neg"),
    ("blurred_hardware_triggers_exit_3_hold", "V2_HOLD", "neg"),
    ("dual_clean_dir_identical_rgba_sha256", "REPRO", "pos"),
    ("v03_synth_angle_without_registered_clean_plate_or_explicit_hw_bbox_blocked", "G1", "neg"),
    ("v03_synth_handheld_liner_blocked_but_cutaway_interior_liner_allowed", "G2", "neg"),
    ("v03_synth_angle_hw_bbox_outside_product_mask_spoofing_blocked", "G4", "neg"),
    ("v03_v2_blur_hold_blocks_direct_export_until_hardware_inlay_or_v2_signoff", "G4", "neg"),
    ("v03_synth_handheld_clean_plate_with_real_hardware_inlay_and_l3_perspective_patch_passes_export", "G4", "pos"),
    ("v03_contact_sheet_renders_full_set_flags_pending_hold_and_same_sku_l_spread", "CONTACT_SHEET", "pos"),
    ("v03_contact_sheet_protected_path_overlap_and_export_collision_blocked", "G5", "neg"),
    ("v10_non_periodic_metal_transparent_master_lock_and_interior_highlight_preservation", "G4", "pos"),
    ("v10_non_periodic_master_lock_still_blocks_sku_delta_e00_color_drift", "G4", "neg"),
]

d = json.load(open(sys.argv[1], encoding="utf-8"))
if not d.get("gate_config_sha256") or not d.get("generated_at"):
    print("FAIL: missing runtime gate_config_sha256 or generated_at in report")
    sys.exit(1)
checks = d.get("checks")
if not isinstance(checks, list) or len(checks) != len(EXPECTED_TUPLES):
    print(f"FAIL: expected exactly {len(EXPECTED_TUPLES)} checks, got {len(checks) if isinstance(checks, list) else 'non-list'}")
    sys.exit(1)

observed_tuples = []
for c in checks:
    if not isinstance(c, dict) or c.get("passed") is not True:
        print("FAIL: non-dict or non-passed check entry:", c)
        sys.exit(1)
    observed_tuples.append((c.get("name"), c.get("gate"), c.get("kind")))

if len(set(observed_tuples)) != len(observed_tuples) or set(observed_tuples) != set(EXPECTED_TUPLES):
    missing = sorted(set(EXPECTED_TUPLES) - set(observed_tuples))
    extra = sorted(set(observed_tuples) - set(EXPECTED_TUPLES))
    print(f"FAIL: tuple set mismatch! missing={missing}, extra={extra}")
    sys.exit(1)

if d.get("total_checks") != len(checks) or d.get("passed_checks") != len(checks) or d.get("failed_checks") != 0:
    print("FAIL: top-level summary counts disagree with recomputed checks[]")
    sys.exit(1)

for g in ("G1", "G2", "G3", "G4", "G5", "G6", "G7"):
    pos_cnt = sum(1 for c in checks if c.get("gate") == g and c.get("kind") == "pos")
    neg_cnt = sum(1 for c in checks if c.get("gate") == g and c.get("kind") == "neg")
    rep_gb = d.get("gate_breakdown", {}).get(g, {})
    if rep_gb.get("pos") != pos_cnt or rep_gb.get("neg") != neg_cnt or pos_cnt < 1 or neg_cnt < 2:
        print(f"FAIL: gate_breakdown[{g}] invalid: rep={rep_gb}, recomputed=({pos_cnt}, {neg_cnt})")
        sys.exit(1)

print(f"PASS: independently verified all {len(checks)}/{len(checks)} locked v1.0 (name, gate, kind) tuples")
PY
