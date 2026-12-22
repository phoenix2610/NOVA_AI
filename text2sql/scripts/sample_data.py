"""Sample rows for a local copy of the factory ERP (one tenant).

SAMPLE DATA: products and categories come from the ERP's own seed.sql; every
other row is generated here with a fixed random seed, so the database and
the evaluation answers are the same on every build. Activity runs from
2026-06-01 to the day before AS_OF.
"""
import datetime as dt
import random
import re
import uuid

TENANT = "11111111-1111-1111-1111-111111111111"
AS_OF = dt.date(2026, 12, 22)
START = dt.date(2026, 6, 1)

CUSTOMERS = ["Sharma Traders", "Sharma Furnishings", "Gupta & Sons", "Mehta Interiors", "Patel Office Solutions",
             "Reddy Constructions", "Kapoor Hotels", "Iyer Architects", "Singh Enterprises", "Verma Furniture Mart",
             "Nair Homes", "Joshi Builders", "Agarwal Exports", "Bansal Offices", "Chopra Realty", "Desai Hospitality",
             "Malhotra Schools", "Khan Decor", "Rao Software Park", "Saxena Clinics", "Kulkarni Studio", "Bose Cafe",
             "Menon Coworking", "Pillai Residency"]
SUPPLIERS = [("Gupta Hardware", ["Hardware"]), ("Shree Timber Mart", ["Raw Material"]), ("Jindal Steel Traders", ["Raw Material"]),
             ("Rang Paints Depot", ["Finish"]), ("Om Fabrics", ["Raw Material"]), ("Balaji Fasteners", ["Hardware"]),
             ("Ganesh Packaging", ["Packaging"]), ("Krishna Plywood", ["Raw Material"]), ("Sai Foam Industries", ["Raw Material"]),
             ("Prakash Metals", ["Raw Material"]), ("Vinayak Hinges", ["Hardware"]), ("National Glass House", ["Raw Material"])]
FIRST = ["Rohit", "Anil", "Sunita", "Rakesh", "Pooja", "Manoj", "Kavita", "Suresh", "Deepak", "Neha", "Vikram", "Asha",
         "Ramesh", "Priya", "Arjun", "Meena", "Sanjay", "Lata", "Imran", "Farah", "Gopal", "Rekha", "Harish", "Usha",
         "Naveen", "Geeta", "Ajay", "Sarita", "Kiran", "Mohan", "Seema", "Ravi", "Anita", "Prakash", "Jyoti", "Dinesh",
         "Shalini", "Tarun", "Bharat", "Nisha"]
LAST = ["Sharma", "Gupta", "Yadav", "Kumar", "Singh", "Patel", "Verma", "Mishra", "Khan", "Das", "Pandey", "Joshi",
        "Rao", "Nair", "Chauhan", "Thakur", "Bhatt", "Saini", "Rawat", "Shetty"]
DEPTS = {"Production": ["Floor Worker", "Machine Operator", "Supervisor"], "Cutting": ["Cutter", "Supervisor"],
         "Assembly": ["Assembler", "Floor Worker", "Supervisor"], "Finishing": ["Polisher", "Painter"],
         "QC": ["QC Inspector"], "Stores": ["Storekeeper", "Helper"], "Sales": ["Sales Executive", "Sales Manager"],
         "Accounts": ["Accountant"], "Maintenance": ["Technician", "Electrician"], "Admin": ["Office Admin", "HR Executive"]}
EXTRA_FINISHED = [("FIN-0006", "Dining Table 6-Seater", "Tables", 26500), ("FIN-0007", "Bookshelf 5-Tier", "Storage", 7800),
                  ("FIN-0008", "Study Desk", "Tables", 6900), ("FIN-0009", "Sofa 3-Seater", "Seating", 32000),
                  ("FIN-0010", "Conference Table 10ft", "Tables", 54000), ("FIN-0011", "Visitor Chair", "Seating", 2600),
                  ("FIN-0012", "Filing Cabinet", "Storage", 9400)]
WASTE_REASONS = ["cutting error", "machine fault", "material defect", "handling damage", "finish rejected in QC",
                 "measurement mistake", "moisture damage"]


class Gen:
    def __init__(self, seed=7):
        self.r = random.Random(seed)

    def uid(self):
        return str(uuid.UUID(int=self.r.getrandbits(128), version=4))

    def day(self, a, b):
        return a + dt.timedelta(days=self.r.randrange((b - a).days + 1))


def _seed_rows(seed_sql):
    cats, prods = [], []
    for m in re.finditer(r"\('" + TENANT + r"','([^']+)','([^']+)'\)", seed_sql):
        cats.append((m.group(1), m.group(2)))
    rx = r"\('([A-Z]{3}-\d{4})','([^']+)','([^']+)','([^']+)','(\w+)',(\d+),(\d+),(\d+),'([^']*)'\)"
    for m in re.finditer(rx, seed_sql):
        prods.append(m.groups())
    return cats, prods


def generate(seed_sql):
    """{table: [row dict]} for the whole sample database."""
    g, r = Gen(), None
    r = g.r
    out = {k: [] for k in ("tenants", "categories", "products", "customers", "suppliers", "employees", "attendance",
                           "purchase_orders", "po_items", "grn_log", "work_orders", "bom_items", "wastage_log",
                           "quotations", "quotation_items", "invoices", "invoice_items", "payments", "leads", "machines",
                           "payroll_runs", "payslips", "advances", "maintenance_logs", "qc_inspections")}
    ts = lambda d: f"{d.isoformat()} 10:00:00+05:30"
    out["tenants"].append({"id": TENANT, "name": "Shree Ganesh Industries", "plan": "growth", "status": "active",
                           "gst_rate": 18.0, "overdue_after_days": 30, "ot_multiplier": 2.0,
                           "created_at": ts(dt.date(2026, 1, 15))})
    cats, prods = _seed_rows(seed_sql)
    cat_id = {}
    for name, sub in cats:
        cid = g.uid()
        cat_id[(name, sub)] = cid
        out["categories"].append({"id": cid, "tenant_id": TENANT, "name": name, "subcategory": sub, "created_at": ts(START)})
    products = []
    for sku, name, cn, cs, unit, stock, reorder, price, desc in prods:
        products.append({"id": g.uid(), "tenant_id": TENANT, "sku": sku, "name": name, "category_id": cat_id[(cn, cs)],
                         "unit": unit, "stock": float(stock), "reorder_level": float(reorder), "price": float(price),
                         "description": desc, "created_at": ts(START), "updated_at": ts(START), "_cat": cn})
    for sku, name, sub, price in EXTRA_FINISHED:
        products.append({"id": g.uid(), "tenant_id": TENANT, "sku": sku, "name": name,
                         "category_id": cat_id[("Finished Good", sub)], "unit": "piece", "stock": float(r.randint(0, 14)),
                         "reorder_level": float(r.choice([2, 3, 4, 5])), "price": float(price), "description": "",
                         "created_at": ts(START), "updated_at": ts(START), "_cat": "Finished Good"})
    finished = [p for p in products if p["_cat"] == "Finished Good"]
    materials = [p for p in products if p["_cat"] != "Finished Good"]
    for p in products:
        out["products"].append({k: v for k, v in p.items() if not k.startswith("_")})

    customers = []
    for i, name in enumerate(CUSTOMERS):
        customers.append({"id": g.uid(), "tenant_id": TENANT, "name": name, "phone": f"98{r.randrange(10**8):08d}",
                          "credit_limit": float(r.choice([50000, 100000, 200000, 300000, 500000])),
                          "created_at": ts(g.day(dt.date(2026, 1, 1), START))})
    out["customers"] = customers
    suppliers = []
    for name, cs in SUPPLIERS:
        suppliers.append({"id": g.uid(), "tenant_id": TENANT, "name": name, "categories": "{" + ",".join(cs) + "}",
                          "phone": f"97{r.randrange(10**8):08d}", "created_at": ts(dt.date(2026, 1, 10)), "_cats": cs})
    out["suppliers"] = [{k: v for k, v in s.items() if not k.startswith("_")} for s in suppliers]

    # employees: "Rohit Sharma" is deliberate (a Sharma who is not a customer)
    emps, used = [], set()
    for i in range(40):
        while True:
            fn, ln = (("Rohit", "Sharma") if i == 0 else ("Anil", "Gupta") if i == 1 else (r.choice(FIRST), r.choice(LAST)))
            if (fn, ln) not in used:
                used.add((fn, ln))
                break
        dept = r.choice(list(DEPTS))
        title = r.choice(DEPTS[dept])
        base = {"Supervisor": 32000, "Sales Manager": 45000, "Accountant": 30000, "Sales Executive": 24000,
                "HR Executive": 26000, "QC Inspector": 22000, "Technician": 21000, "Electrician": 23000}.get(title, 16000)
        emps.append({"id": g.uid(), "tenant_id": TENANT, "emp_code": f"E{i + 1:03d}", "name": f"{fn} {ln}",
                     "job_title": title, "department": dept, "shift": r.choice(["morning", "morning", "evening", "night"]),
                     "salary": float(base + 500 * r.randint(0, 12)), "join_date": g.day(dt.date(2019, 1, 1), dt.date(2026, 9, 1)).isoformat(),
                     "status": "inactive" if i in (7, 19, 28, 33) else "active", "pf_applicable": 1, "esi_applicable": 1,
                     "created_at": ts(START)})
    out["employees"] = emps
    d = dt.date(2026, 9, 1)
    while d < AS_OF:
        if d.weekday() != 6:
            for e in emps:
                if e["status"] != "active" or e["join_date"] > d.isoformat():
                    continue
                st = r.choices(["present", "absent", "half-day", "leave"], [88, 5, 3, 4])[0]
                row = {"id": g.uid(), "tenant_id": TENANT, "employee_id": e["id"], "date": d.isoformat(), "status": st,
                       "ot_hours": float(r.choice([0, 0, 0, 0, 1, 2, 3])) if st == "present" else 0.0,
                       "created_at": ts(d)}
                if st in ("present", "half-day"):
                    row["check_in"] = f"0{r.choice([8, 9])}:{r.randrange(60):02d}"
                    row["check_out"] = f"{r.choice([13, 14]) if st == 'half-day' else r.choice([17, 18, 19])}:{r.randrange(60):02d}"
                out["attendance"].append(row)
        d += dt.timedelta(days=1)

    # purchasing
    for i in range(72):
        s = r.choice(suppliers)
        od = g.day(START, AS_OF - dt.timedelta(days=1))
        age = (AS_OF - od).days
        status = r.choices(["received", "partial", "pending", "cancelled"],
                           [80, 10, 4, 6] if age > 30 else [25, 25, 45, 5])[0]
        po = {"id": g.uid(), "tenant_id": TENANT, "po_number": f"PO-2026-{i + 1:04d}", "supplier_id": s["id"],
              "status": status, "order_date": od.isoformat(), "expected_delivery": (od + dt.timedelta(days=r.randint(5, 20))).isoformat(),
              "created_at": ts(od)}
        out["purchase_orders"].append(po)
        pool = [p for p in materials if any(c == p["_cat"] for c in s["_cats"])] or materials
        for p in r.sample(pool, min(len(pool), r.randint(1, 4))):
            qty = float(r.choice([5, 10, 20, 25, 50, 100]))
            rec = qty if status == "received" else (qty * r.choice([0.3, 0.5, 0.6]) if status == "partial" else 0.0)
            item = {"id": g.uid(), "tenant_id": TENANT, "po_id": po["id"], "product_id": p["id"], "item_name": p["name"],
                    "quantity": qty, "unit_price": round(p["price"] * r.uniform(0.82, 0.97), 2), "received_qty": rec}
            out["po_items"].append(item)
            if rec > 0:
                out["grn_log"].append({"id": g.uid(), "tenant_id": TENANT, "po_id": po["id"], "po_item_id": item["id"],
                                       "product_id": p["id"], "quantity_received": rec,
                                       "received_at": ts(min(AS_OF - dt.timedelta(days=1), od + dt.timedelta(days=r.randint(3, 15))))})

    # production: bill of materials, work orders, wastage
    for p in finished:
        for m in r.sample(materials, r.randint(3, 6)):
            out["bom_items"].append({"id": g.uid(), "tenant_id": TENANT, "finished_product_id": p["id"],
                                     "material_product_id": m["id"], "qty_per_unit": float(r.choice([0.5, 1, 2, 4, 8]))})
    stages = ["pending", "raw-issued", "cutting", "assembly", "qc", "packed", "completed"]
    for i in range(112):
        sd = g.day(START, AS_OF - dt.timedelta(days=1))
        age = (AS_OF - sd).days
        st = "completed" if age > 35 and r.random() < 0.92 else r.choice(stages)
        out["work_orders"].append({"id": g.uid(), "tenant_id": TENANT, "wo_number": f"WO-2026-{i + 1:04d}",
                                   "product_id": r.choice(finished)["id"], "quantity": float(r.choice([2, 4, 5, 6, 10, 12, 20, 25, 40])),
                                   "status": st, "assigned_dept": r.choice(["Production", "Cutting", "Assembly", "Finishing"]),
                                   "start_date": sd.isoformat(), "due_date": (sd + dt.timedelta(days=r.randint(7, 25))).isoformat(),
                                   "created_at": ts(sd)})
    for i in range(140):
        p = r.choice(materials)
        q = float(r.choice([1, 2, 3, 5, 8, 10]))
        out["wastage_log"].append({"id": g.uid(), "tenant_id": TENANT, "product_id": p["id"], "quantity": q,
                                   "stage": r.choice(["raw-issued", "cutting", "assembly", "qc", "packed"]),
                                   "reason": r.choice(WASTE_REASONS), "department": r.choice(["Cutting", "Assembly", "Finishing", "Production"]),
                                   "estimated_loss": round(q * p["price"], 2), "date": g.day(START, AS_OF - dt.timedelta(days=1)).isoformat(),
                                   "created_at": ts(START)})

    # sales: quotations -> invoices -> payments
    weights = [r.uniform(0.3, 3.0) for _ in customers]
    inv_no = 0
    for i in range(300):
        c = r.choices(customers, weights)[0]
        qd = g.day(START, AS_OF - dt.timedelta(days=2))
        age = (AS_OF - qd).days
        st = r.choices(["accepted", "rejected", "expired", "sent", "draft"], [62, 12, 10, 10, 6] if age > 20 else [30, 5, 0, 45, 20])[0]
        q = {"id": g.uid(), "tenant_id": TENANT, "quote_number": f"QT-2026-{i + 1:04d}", "customer_id": c["id"],
             "status": st, "valid_until": (qd + dt.timedelta(days=15)).isoformat(), "created_at": ts(qd)}
        out["quotations"].append(q)
        lines = []
        for p in r.sample(finished, r.randint(1, 4)):
            qty = float(r.choice([1, 1, 2, 2, 3, 4, 5, 6, 8, 10, 12]))
            price = p["price"] * r.choice([1, 1, 0.97, 0.95])
            lines.append((p, qty, round(price, 2)))
            out["quotation_items"].append({"id": g.uid(), "tenant_id": TENANT, "quotation_id": q["id"], "product_id": p["id"],
                                           "product_name": p["name"], "quantity": qty, "unit_price": round(price, 2)})
        if st != "accepted":
            continue
        inv_no += 1
        idate = min(AS_OF - dt.timedelta(days=1), qd + dt.timedelta(days=r.randint(1, 10)))
        sub = round(sum(q_ * p_ for _p, q_, p_ in lines), 2)
        disc = round(sub * r.choice([0, 0, 0, 0.02, 0.05]), 2)
        gst = round((sub - disc) * 0.18, 2)
        total = round(sub - disc + gst, 2)
        inv = {"id": g.uid(), "tenant_id": TENANT, "invoice_number": f"INV-2026-{inv_no:04d}", "customer_id": c["id"],
               "quotation_id": q["id"], "invoice_date": idate.isoformat(), "due_date": (idate + dt.timedelta(days=30)).isoformat(),
               "subtotal": sub, "discount": disc, "gst_amount": gst, "grand_total": total, "created_at": ts(idate)}
        out["invoices"].append(inv)
        for p, qty, price in lines:
            out["invoice_items"].append({"id": g.uid(), "tenant_id": TENANT, "invoice_id": inv["id"], "product_id": p["id"],
                                         "product_name": p["name"], "quantity": qty, "unit_price": price, "discount": 0.0,
                                         "total": round(qty * price, 2)})
        age = (AS_OF - idate).days
        kind = r.choices(["full", "partial", "none"], [78, 14, 8] if age > 45 else [45, 25, 30])[0]
        if kind == "none":
            continue
        parts = [total] if kind == "full" and r.random() < 0.7 else ([round(total * 0.5, 2), round(total - round(total * 0.5, 2), 2)]
                                                                    if kind == "full" else [round(total * r.choice([0.3, 0.4, 0.6]), 2)])
        pd = idate
        for amt in parts:
            pd = min(AS_OF - dt.timedelta(days=1), pd + dt.timedelta(days=r.randint(0, 25)))
            out["payments"].append({"id": g.uid(), "tenant_id": TENANT, "invoice_id": inv["id"], "customer_id": c["id"],
                                    "amount": amt, "payment_mode": r.choice(["UPI", "NEFT", "Cheque", "Cash", "RTGS"]),
                                    "paid_on": pd.isoformat(), "created_at": ts(pd)})

    cities = ["Pune", "Mumbai", "Nagpur", "Nashik", "Bengaluru", "Hyderabad", "Ahmedabad", "Indore"]
    for i in range(44):
        cd = g.day(START, AS_OF - dt.timedelta(days=1))
        out["leads"].append({"id": g.uid(), "tenant_id": TENANT, "name": f"{r.choice(FIRST)} {r.choice(LAST)}",
                             "company": f"{r.choice(LAST)} {r.choice(['Offices', 'Interiors', 'Hotels', 'Schools', 'Homes'])}",
                             "city": r.choice(cities), "source": r.choice(["referral", "walk-in", "website", "exhibition", "cold-call", "whatsapp"]),
                             "stage": r.choices(["new", "contacted", "quoted", "negotiation", "won", "lost"], [20, 20, 18, 12, 15, 15])[0],
                             "est_value": float(r.choice([40000, 75000, 120000, 250000, 400000, 800000])),
                             "created_at": ts(cd), "updated_at": ts(cd)})
    for i, (name, dept) in enumerate([("Panel Saw", "Cutting"), ("CNC Router", "Cutting"), ("Edge Bander", "Cutting"),
                                      ("Spray Booth", "Finishing"), ("Air Compressor", "Production"), ("Drill Press", "Assembly"),
                                      ("Pneumatic Stapler", "Assembly"), ("Sanding Machine", "Finishing"), ("Hot Press", "Production"),
                                      ("Forklift", "Stores")]):
        out["machines"].append({"id": g.uid(), "tenant_id": TENANT, "code": f"M-{i + 1:02d}", "name": name, "department": dept,
                                "criticality": r.choice(["low", "medium", "high"]),
                                "status": r.choices(["running", "idle", "under-maintenance", "breakdown"], [70, 15, 10, 5])[0],
                                "created_at": ts(START)})

    # payroll for Sep-Nov from attendance; a few salary advances
    for y, m in ((2026, 9), (2026, 10), (2026, 11)):
        period = f"{y}-{m:02d}"
        run = {"id": g.uid(), "tenant_id": TENANT, "period": period, "status": "paid" if m < 11 else "approved",
               "created_at": ts(dt.date(y, m, 28))}
        gross_t = ded_t = net_t = 0.0
        for e in emps:
            days = [a for a in out["attendance"] if a["employee_id"] == e["id"] and a["date"].startswith(period)]
            if not days:
                continue
            present = sum(1 for a in days if a["status"] == "present") + 0.5 * sum(1 for a in days if a["status"] == "half-day")
            paid = present + sum(1 for a in days if a["status"] == "leave")
            ot = sum(a["ot_hours"] for a in days)
            basic = round(e["salary"] * paid / 26, 2)
            ot_amt = round(e["salary"] / 26 / 8 * 2 * ot, 2)
            gross = basic + ot_amt
            pf = round(min(basic, 15000) * 0.12, 2)
            esi = round(gross * 0.0075, 2) if gross <= 21000 else 0.0
            net = round(gross - pf - esi, 2)
            gross_t, ded_t, net_t = gross_t + gross, ded_t + pf + esi, net_t + net
            out["payslips"].append({"id": g.uid(), "tenant_id": TENANT, "run_id": run["id"], "employee_id": e["id"],
                                    "present_days": present, "paid_days": paid, "ot_hours": ot, "basic": basic,
                                    "ot_amount": ot_amt, "gross": gross, "pf_employee": pf, "pf_employer": pf,
                                    "esi_employee": esi, "esi_employer": round(gross * 0.0325, 2) if esi else 0.0,
                                    "tds": 0.0, "advance_deduct": 0.0, "net_pay": net})
        run.update(gross_total=round(gross_t, 2), deduct_total=round(ded_t, 2), net_total=round(net_t, 2))
        out["payroll_runs"].append(run)
    for e in r.sample([e for e in emps if e["status"] == "active"], 9):
        amt = float(r.choice([2000, 3000, 5000, 8000, 10000]))
        rec = float(r.choice([0, amt / 2, amt]))
        out["advances"].append({"id": g.uid(), "tenant_id": TENANT, "employee_id": e["id"], "amount": amt,
                                "given_on": g.day(dt.date(2026, 8, 1), AS_OF - dt.timedelta(days=1)).isoformat(),
                                "reason": r.choice(["medical", "festival", "family function", "school fees"]),
                                "recovered": rec, "closed": int(rec == amt), "created_at": ts(START)})

    # maintenance history and quality inspections
    for i in range(36):
        mc = r.choice(out["machines"])
        kind = r.choices(["preventive", "breakdown", "inspection", "calibration"], [50, 25, 15, 10])[0]
        sd = g.day(START, AS_OF - dt.timedelta(days=1))
        mins = r.choice([30, 60, 90, 120, 240, 480]) * (3 if kind == "breakdown" else 1)
        out["maintenance_logs"].append({"id": g.uid(), "tenant_id": TENANT, "machine_id": mc["id"], "kind": kind,
                                        "started_at": ts(sd), "ended_at": ts(sd), "downtime_mins": mins,
                                        "cost": float(r.choice([0, 500, 1500, 3000, 8000, 15000])),
                                        "performed_by": r.choice(["in-house", "vendor"]), "created_at": ts(sd)})
    for i, wo in enumerate(w for w in out["work_orders"] if w["status"] in ("qc", "packed", "completed")):
        n = float(r.choice([5, 10, 20]))
        rej = float(r.choice([0, 0, 0, 1, 2]))
        rw = float(r.choice([0, 0, 1]))
        out["qc_inspections"].append({"id": g.uid(), "tenant_id": TENANT, "inspection_no": f"QC-2026-{i + 1:04d}",
                                      "work_order_id": wo["id"], "product_id": wo["product_id"], "stage": "qc",
                                      "sampled_qty": n, "passed_qty": n - rej - rw, "rejected_qty": rej, "rework_qty": rw,
                                      "result": "pass" if rej == 0 and rw == 0 else ("rework" if rej == 0 else "fail"),
                                      "inspected_on": min(AS_OF - dt.timedelta(days=1),
                                                          dt.date.fromisoformat(wo["start_date"]) + dt.timedelta(days=r.randint(3, 12))).isoformat(),
                                      "created_at": ts(START)})
    return out
