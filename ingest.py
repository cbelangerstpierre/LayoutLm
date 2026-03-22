# ingest.py
# Goal: insert structured rows into Supabase
# Run: python ingest.py

import json
from pathlib import Path
from supabase import create_client
from postprocess import process_page

# ── CONFIG ────────────────────────────────────────────────────────────────────
SUPABASE_URL  = "https://xribtxqqqcsrjqjltrwp.supabase.co"
SUPABASE_KEY  = "passord"
PARSER_JSON   = "parsers/report-canadavie.parser.json"
PAGES_FOLDER  = "pages/canadavie"
PAGE_NUMBER   = 45
SOURCE_TYPE   = "pdf"
# ─────────────────────────────────────────────────────────────────────────────

sb = create_client(SUPABASE_URL, SUPABASE_KEY)


def upsert_get_id(table, match_col, match_val, data):
    """Upsert a row and return its id."""
    if match_val is None:
        return None
    # check if exists
    res = sb.table(table).select("id").eq(match_col, match_val).limit(1).execute()
    if res.data:
        return res.data[0]["id"]
    # insert
    res = sb.table(table).insert(data).execute()
    return res.data[0]["id"]


def get_or_create_report(parser_json_path, firm_id, insurer_id,
                          report_date_start, report_date_end):
    data = json.loads(Path(parser_json_path).read_text(encoding="utf-8"))
    file_hash = data["file"]["hash"].replace("sha256:", "")
    file_name = data["file"]["name"]

    res = sb.table("reports").select("id").eq("file_hash", file_hash).limit(1).execute()
    if res.data:
        return res.data[0]["id"]

    res = sb.table("reports").insert({
        "firm_id":             firm_id,
        "insurer_id":          insurer_id,
        "report_period_start": report_date_start,
        "report_period_end":   report_date_end,
        "source_type":         SOURCE_TYPE,
        "file_hash":           file_hash,
        "stored_path":         file_name,
        "status":              "processed",
    }).execute()
    return res.data[0]["id"]


def ingest_rows(rows):
    ingested = 0
    skipped  = 0

    for row in rows:
        try:
            # ── 1. INSURER ────────────────────────────────────────────────
            insurer_name = row.get("insurer_name")
            if not insurer_name:
                print(f"  SKIP — no insurer_name")
                skipped += 1
                continue

            insurer_id = upsert_get_id("insurers", "name", insurer_name,
                {"name": insurer_name})

            # ── 2. FIRM ───────────────────────────────────────────────────
            firm_code  = row.get("firm_code")
            firm_name  = row.get("firm_name", "UNKNOWN")
            firm_id    = upsert_get_id("firms", "firm_code", firm_code,
                {"firm_code": firm_code, "firm_name": firm_name}) if firm_code else None

            # ── 3. ADVISOR ────────────────────────────────────────────────
            advisor_code = row.get("advisor_code")
            advisor_name = row.get("advisor_name", "UNKNOWN")
            advisor_id   = upsert_get_id("advisors", "advisor_code", advisor_code, {
                "advisor_code": advisor_code,
                "advisor_name": advisor_name,
                "firm_id":      firm_id,
            }) if advisor_code else None

            # ── 4. CLIENT ─────────────────────────────────────────────────
            client_name = row.get("client_name")
            client_code = row.get("client_code")
            client_id   = None
            if client_name:
                if client_code:
                    client_id = upsert_get_id("clients", "client_code", client_code, {
                        "client_name": client_name,
                        "client_code": client_code,
                    })
                else:
                    res = sb.table("clients").select("id").eq("client_name", client_name).limit(1).execute()
                    if res.data:
                        client_id = res.data[0]["id"]
                    else:
                        res = sb.table("clients").insert({"client_name": client_name}).execute()
                        client_id = res.data[0]["id"]

            # ── 5. POLICY ─────────────────────────────────────────────────
            policy_number = row.get("policy_number")
            if not policy_number:
                print(f"  SKIP — no policy_number")
                skipped += 1
                continue

            policy_id = upsert_get_id("policies", "policy_number", policy_number, {
                "policy_number": policy_number,
                "insurer_id":    insurer_id,
                "issue_date":    row.get("issue_date"),
            })

            # ── 6. POLICY ADVISOR ─────────────────────────────────────────
            if advisor_id:
                share_rate = row.get("share_rate", 1.0) or 1.0
                res = sb.table("policy_advisors").select("id")\
                    .eq("policy_id", policy_id)\
                    .eq("advisor_id", advisor_id)\
                    .is_("effective_to", "null")\
                    .limit(1).execute()
                if not res.data:
                    sb.table("policy_advisors").insert({
                        "policy_id":  policy_id,
                        "advisor_id": advisor_id,
                        "firm_id":    firm_id,
                        "share_rate": share_rate,
                    }).execute()

            # ── 7. POLICY CONTRACT ────────────────────────────────────────
            contract_subcode = row.get("contract_subcode")
            product_code     = row.get("product_code", "UNKNOWN")
            fund_number      = row.get("fund_number")

            res = sb.table("policy_contracts").select("id")\
                .eq("policy_id", policy_id)\
                .eq("contract_subcode", contract_subcode or "")\
                .limit(1).execute()

            if res.data:
                contract_id = res.data[0]["id"]
            else:
                res = sb.table("policy_contracts").insert({
                    "policy_id":        policy_id,
                    "product_code":     product_code,
                    "contract_subcode": contract_subcode,
                    "fund_number":      fund_number,
                }).execute()
                contract_id = res.data[0]["id"]

            # ── 8. CONTRACT CLIENT ────────────────────────────────────────
            if client_id:
                res = sb.table("contract_clients").select("policy_contract_id")\
                    .eq("policy_contract_id", contract_id)\
                    .eq("client_id", client_id)\
                    .limit(1).execute()
                if not res.data:
                    sb.table("contract_clients").insert({
                        "policy_contract_id": contract_id,
                        "client_id":          client_id,
                    }).execute()

            # ── 9. REPORT ─────────────────────────────────────────────────
            report_id = get_or_create_report(
                PARSER_JSON, firm_id, insurer_id,
                row.get("report_date_start"),
                row.get("report_date_end"),
            )

            # ── 10. TRANSACTION ───────────────────────────────────────────
            sb.table("policy_transactions").insert({
                "policy_contract_id":  contract_id,
                "report_id":           report_id,
                "transaction_date":    row.get("transaction_date"),
                "report_date":         row.get("report_date"),
                "transaction_type":    row.get("operation_type"),
                "premium_amount":      row.get("premium_amount"),
                "commissionable_base": row.get("premium_amount"),
                "commission_rate":     row.get("commission_rate"),
                "commission_received": row.get("commission_received"),
                "payment_amount":      row.get("commission_received"),
                "chargeback_rate":     row.get("chargeback_rate"),
                "chargeback_amount":   row.get("chargeback_amount"),
                "trailer_rate":        row.get("trailer_rate"),
                "trailer_commission":  row.get("trailer_commission"),
                "bonus_amount":        row.get("bonus_amount"),
                "balance_due":         row.get("balance_due"),
                "page":                row.get("page"),
            }).execute()

            ingested += 1
            print(f"  ✓ {policy_number} — {client_name}")

        except Exception as e:
            print(f"  ✗ ERROR on {row.get('policy_number', '?')}: {e}")
            skipped += 1

    return ingested, skipped


def main():
    print(f"Processing page {PAGE_NUMBER}...")
    rows = process_page(PARSER_JSON, PAGES_FOLDER, PAGE_NUMBER)
    print(f"Extracted {len(rows)} rows\n")

    ingested, skipped = ingest_rows(rows)
    print(f"\nDone — {ingested} ingested, {skipped} skipped")


if __name__ == "__main__":
    main()