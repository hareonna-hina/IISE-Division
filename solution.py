import pandas as pd
import numpy as np
import random
import heapq
import gurobipy as gp
from gurobipy import GRB

def part1_stochastic_demand():
    """
    Part 1: Stochastic Demand Modeling & Validation
    Trains on Month 1-6, validates on Month 7-12, and generates scenarios.
    """
    print("\n" + "="*60)
    print("Starting Part 1: Macro Stochastic Demand Forecasting & Validation")
    print("="*60)
    
    df = pd.read_csv('Daily Resident Volume.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df['Month'] = df['Date'].dt.month

    avg_hours = {
        'ESS': {'RN': 1.85,  'LPN': 1.36,  'CNA': 3.60},
        'SCH': {'RN': 1.365, 'LPN': 0.845, 'CNA': 3.40},
        'SCL': {'RN': 1.365, 'LPN': 0.845, 'CNA': 3.40},
        'CCX': {'RN': 1.034, 'LPN': 0.682, 'CNA': 3.28},
        'BSS': {'RN': 0.75,  'LPN': 0.55,  'CNA': 3.00},
        'RPF': {'RN': 0.75,  'LPN': 0.556, 'CNA': 3.28}
    }

    staff_types = ['RN', 'LPN', 'CNA']
    acuity_cats = ['ESS', 'CCX', 'SCH', 'SCL', 'RPF', 'BSS']
    
    # 1. Calculate deterministic daily workload demand D_{k,t}
    for k in staff_types:
        df[f'Demand_{k}'] = sum(df[cat] * avg_hours[cat][k] for cat in acuity_cats)

    # 2. Split into Train (M1-M6) and Test (M7-M12)
    df_train = df[df['Month'] <= 6].copy()
    df_test = df[df['Month'] > 6].copy()

    # 3. Parameter Extraction (Based ONLY on Train data for rigor)
    mu = {k: df_train[f'Demand_{k}'].mean() for k in staff_types}
    S_m = {k: {} for k in staff_types}
    sigma_sq = {k: 0 for k in staff_types}

    for k in staff_types:
        monthly_avg = df_train.groupby('Month')[f'Demand_{k}'].mean()
        for m in range(1, 7):
            S_m[k][m] = monthly_avg[m] / mu[k]
            
        residuals = df_train.apply(lambda row: row[f'Demand_{k}'] - mu[k] * S_m[k][row['Month']], axis=1)
        sigma_sq[k] = np.var(residuals)

    # =========================================================================
    # VALIDATION PHASE: Predict Month 7-12 and export comparison
    # =========================================================================
    np.random.seed(42)
    comparison_cols = ['Date']
    
    for k in staff_types:
        predicted_vals = []
        for _, row in df_test.iterrows():
            noise = np.random.normal(0, np.sqrt(sigma_sq[k]))
            # S_m is assumed 1.0 for future months since we only trained on M1-M6
            pred = max(0, mu[k] * 1.0 + noise) 
            predicted_vals.append(pred)
            
        df_test[f'Predicted_D_{k}'] = predicted_vals
        df_test[f'Error_D_{k}'] = np.abs(df_test[f'Demand_{k}'] - df_test[f'Predicted_D_{k}'])
        comparison_cols.extend([f'Demand_{k}', f'Predicted_D_{k}', f'Error_D_{k}'])

    df_comparison = df_test[comparison_cols].copy()
    df_comparison.to_csv('Prediction_vs_Actual_Comparison.csv', index=False)
    print("-> Validation complete! Comparison saved to 'Prediction_vs_Actual_Comparison.csv'")

    # =========================================================================
    # SCENARIO GENERATION: For Part 2 Gurobi Model
    # =========================================================================
    num_scenarios = 5
    months_to_plan = [1, 2, 3, 4, 5, 6]
    S_set = range(num_scenarios)
    days_per_month = 30
    T_m = list(range(1, days_per_month + 1))

    D_kts = {} 
    for k in staff_types:
        for m in months_to_plan:
            for t in T_m:
                for s in S_set:
                    noise = np.random.normal(0, np.sqrt(sigma_sq[k]))
                    demand_val = mu[k] * S_m[k][m] + noise
                    D_kts[k, m, t, s] = max(0, demand_val)

    print("-> Scenarios generated successfully for Part 2.")
    return D_kts, staff_types, months_to_plan, T_m, S_set

def part2_capacity_planning(D_kts, staff_types, months_to_plan, T_m, S_set):
    """
    Part 2: Multi-Period Workforce Capacity Planning Model
    Optimize hiring, firing, and agency staffing strategies for the next 6 months using Gurobi.
    """
    print("\n" + "="*60)
    print("Starting Part 2: Gurobi Meso-level Multi-Period Workforce Capacity Planning")
    print("="*60)
    
    # Assumed parameters
    H_k = {'RN': 7.5, 'LPN': 7.5, 'CNA': 7.5}
    c_k = {'RN': 6000, 'LPN': 4500, 'CNA': 3000}
    c_H = {'RN': 1000, 'LPN': 750, 'CNA': 500}
    c_F = {'RN': 2000, 'LPN': 1500, 'CNA': 1000}
    c_A = {'RN': 60, 'LPN': 45, 'CNA': 25}
    beta_k = {'RN': 1.0, 'LPN': 1.0, 'CNA': 1.0}
    p_RN_min = 0.2
    N_k0 = {'RN': 12, 'LPN': 12, 'CNA': 30}
    num_scenarios = len(S_set)

    model = gp.Model("Capacity_Planning")
    
    N = model.addVars(staff_types, months_to_plan, vtype=GRB.INTEGER, name="N")
    H = model.addVars(staff_types, months_to_plan, vtype=GRB.INTEGER, name="H")
    F = model.addVars(staff_types, months_to_plan, vtype=GRB.INTEGER, name="F")
    O = model.addVars(staff_types, months_to_plan, T_m, S_set, vtype=GRB.CONTINUOUS, name="O")

    # Objective Function: Fixed employment cost + Expected agency cost
    fixed_costs = gp.quicksum(c_k[k]*N[k,m] + c_H[k]*H[k,m] + c_F[k]*F[k,m] 
                              for k in staff_types for m in months_to_plan)
    expected_agency = gp.quicksum(c_A[k] * O[k,m,t,s] 
                                  for k in staff_types for m in months_to_plan for t in T_m for s in S_set) / num_scenarios
    model.setObjective(fixed_costs + expected_agency, GRB.MINIMIZE)

    # Constraints
    for m in months_to_plan:
        model.addConstr(N['RN', m] >= p_RN_min * gp.quicksum(N[k, m] for k in staff_types), name=f"SkillMix_{m}")
        for k in staff_types:
            if m == months_to_plan[0]:
                model.addConstr(N[k, m] == N_k0[k] + H[k, m] - F[k, m], name=f"Bal_{k}_{m}")
            else:
                model.addConstr(N[k, m] == N[k, m-1] + H[k, m] - F[k, m], name=f"Bal_{k}_{m}")
            for t in T_m:
                for s in S_set:
                    model.addConstr(N[k, m] * H_k[k] + O[k, m, t, s] >= beta_k[k] * D_kts[k, m, t, s])

    model.setParam('OutputFlag', 0) # Turn off verbose output
    model.optimize()

    if model.status == GRB.OPTIMAL:
        print(f"Part 2 Optimization Successful! Total Expected Cost: ${model.ObjVal:,.2f}")
        res = []
        for m in months_to_plan:
            for k in staff_types:
                res.append({'Month': m, 'Staff_Type': k, 'Employed': round(N[k,m].X), 
                            'Hired': round(H[k,m].X), 'Fired': round(F[k,m].X)})
        pd.DataFrame(res).to_csv('Part2_Capacity_Plan.csv', index=False)
        print("-> Capacity planning results saved to 'Part2_Capacity_Plan.csv'")
    else:
        print("Part 2 Optimization Failed")


def part3_biweekly_scheduling():
    """
    Part 3: Rolling Horizon Biweekly Scheduling with Dimensionality Reduction
    Only generates decision variables for patients on the specific days they are present.
    """
    print("\n" + "="*60)
    print("Starting Part 3: Optimized Biweekly Scheduling (Dimensionality Reduction)")
    print("="*60)
    
    # 1. Simulate patient dynamics (Generate data for 6 months / 182 days)
    df = pd.read_csv('Daily Resident Volume.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df_6months = df.head(182).copy()
    
    categories = ['ESS', 'CCX', 'SCH', 'SCL', 'RPF', 'BSS']
    active_patients = {cat: [] for cat in categories}
    vacant_ids = {cat: [] for cat in categories}  
    max_id = {cat: 0 for cat in categories}       
    
    presence_records = []
    random.seed(42)
    
    for idx, row in df_6months.iterrows():
        date = row['Date']
        for cat in categories:
            current_vol = int(row[cat])
            active_count = len(active_patients[cat])
            
            if current_vol > active_count:
                for _ in range(current_vol - active_count):
                    new_id_num = heapq.heappop(vacant_ids[cat]) if vacant_ids[cat] else (max_id[cat] + 1)
                    if not vacant_ids[cat]: max_id[cat] += 1
                    active_patients[cat].append(f"{cat}{new_id_num:04d}")
            elif current_vol < active_count:
                departing = random.sample(active_patients[cat], active_count - current_vol)
                for pid in departing:
                    active_patients[cat].remove(pid)
                    heapq.heappush(vacant_ids[cat], int(pid[3:]))
            
            for pid in active_patients[cat]:
                presence_records.append({'Date': date, 'Patient_ID': pid, 'Category': cat})

    presence_df = pd.DataFrame(presence_records)
    
    # 2. Basic nurse setup
    nurses_FT = list(range(101, 131)) 
    nurses_PT_H1 = list(range(301, 309)) 
    nurses_PT_H2 = list(range(309, 317)) 
    
    all_dates = df_6months['Date'].tolist()
    master_schedule = []
    master_assignment = []
    
    num_periods = len(all_dates) // 14
    
    # 3. Rolling horizon loop
    for period in range(num_periods):
        start_idx = period * 14
        end_idx = start_idx + 14
        target_dates_dt = all_dates[start_idx:end_idx]
        days_str = [t.strftime('%Y-%m-%d') for t in target_dates_dt]
        
        print(f"\n--- Solving Biweekly Period {period + 1}/{num_periods}: {days_str[0]} to {days_str[-1]} ---")
        
        current_month = target_dates_dt[0].month
        available_nurses = nurses_FT + nurses_PT_H1 if current_month <= 6 else nurses_FT + nurses_PT_H2
            
        biweekly_presence = presence_df[presence_df['Date'].isin(target_dates_dt)]
        unique_patients = biweekly_presence['Patient_ID'].unique()
        
        # KEY IMPROVEMENT: Generate valid (patient, date) tuples to eliminate dummy variables
        active_patient_days = []
        patients_on_day = {t: [] for t in days_str}
        
        for _, row in biweekly_presence.iterrows():
            r = row['Patient_ID']
            t = row['Date'].strftime('%Y-%m-%d')
            active_patient_days.append((r, t))
            patients_on_day[t].append(r)

        # 4. Build and solve the Gurobi model
        model = gp.Model(f"Biweekly_Scheduling_P{period}")
        model.setParam('OutputFlag', 0) 
        
        x = model.addVars(available_nurses, days_str, vtype=GRB.BINARY, name="x")
        u = model.addVars(available_nurses, unique_patients, vtype=GRB.BINARY, name="u")
        
        # KEY IMPROVEMENT: Only create y variables for days the patient is ACTUALLY present
        valid_y_indices = [(i, r, t) for i in available_nurses for (r, t) in active_patient_days]
        y = model.addVars(valid_y_indices, vtype=GRB.BINARY, name="y")
        
        A_agency = model.addVars(days_str, vtype=GRB.CONTINUOUS, lb=0, name="A_agency")

        # Objective Function
        alpha_3, alpha_4 = 1.0, 50.0 
        model.setObjective(alpha_3 * gp.quicksum(u[i, r] for i in available_nurses for r in unique_patients) + 
                           alpha_4 * gp.quicksum(A_agency[t] for t in days_str), GRB.MINIMIZE)
        
        # Constraints
        MAX_RESIDENTS = 8 # (this parameter can be tuned to adjust workload)
        Z_min = 10
        L_max = 6

        # 1. Assignment Integrity (Only loops over valid patient-days)
        for (r, t) in active_patient_days:
            model.addConstr(gp.quicksum(y[i, r, t] for i in available_nurses) == 1)
                
        # 2 & 3. Workload limits and Work Status rules
        for t in days_str:
            for i in available_nurses:
                if patients_on_day[t]:
                    # Max workload cap
                    model.addConstr(gp.quicksum(y[i, r, t] for r in patients_on_day[t]) <= MAX_RESIDENTS * x[i, t])
                    # Nurse must be working to be assigned
                    for r in patients_on_day[t]:
                        model.addConstr(y[i, r, t] <= x[i, t])

        # 4. Continuity Tracking
        for i in available_nurses:
            for (r, t) in active_patient_days:
                model.addConstr(y[i, r, t] <= u[i, r])

        # 5. Min working days for Full-Time staff
        for i in nurses_FT:
            model.addConstr(gp.quicksum(x[i, t] for t in days_str) >= Z_min)

        # 6. Max consecutive working days
        for i in available_nurses:
            for start_day in range(len(days_str) - L_max):
                model.addConstr(gp.quicksum(x[i, days_str[start_day + d]] for d in range(L_max + 1)) <= L_max)

        # Use MIPFocus to prioritize finding feasible solutions quickly
        model.setParam('MIPFocus', 1) 
        model.setParam('TimeLimit', 120)
        model.setParam('MIPGap', 0.05)
        model.optimize()
        
        # 5. Extract results (checking if the variable exists in our reduced dictionary)
        if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT] and model.SolCount > 0:
            print("Optimization for this biweekly period successful!")
            for i in available_nurses:
                for t in days_str:
                    if x[i, t].X > 0.5:
                        master_schedule.append({
                            'Nurse_ID': i, 
                            'Type': "FT" if i in nurses_FT else "PT", 
                            'Date': t, 
                            'Working': 1
                        })
                    for r in patients_on_day[t]:
                        if (i, r, t) in y and y[i, r, t].X > 0.5:
                            master_assignment.append({
                                'Date': t, 
                                'Nurse_ID': i, 
                                'Patient_ID': r
                            })
        else:
            print("No feasible solution for this biweekly period, skipping record.")

    pd.DataFrame(master_schedule).to_csv('Part3_Nurse_Schedule_6Months.csv', index=False)
    pd.DataFrame(master_assignment).to_csv('Part3_Patient_Assignment_6Months.csv', index=False)
    
    print("\nPart 3 complete!")
    print("-> 6-month complete nurse schedule saved to 'Part3_Nurse_Schedule_6Months.csv'")

if __name__ == "__main__":
    D_kts, staff_types, months_to_plan, T_m, S_set = part1_stochastic_demand()
    part2_capacity_planning(D_kts, staff_types, months_to_plan, T_m, S_set)
    part3_biweekly_scheduling()
    print("\nAll processes completed successfully!")