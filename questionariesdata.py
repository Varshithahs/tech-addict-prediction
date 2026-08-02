import pandas as pd
import numpy as np

print("="*70)
print("CREATING SCIENTIFIC QUESTIONNAIRE DATASET")
print("="*70)

np.random.seed(42)
n_samples = 5000

def generate_questionnaire_data():
    data = []
    
    for _ in range(n_samples):
        base_addiction_level = np.random.choice([0,1,2,3,4], p=[0.2]*5)

        # Screen time & sleep hours (NON-OVERLAPPING)
        if base_addiction_level == 0:          # No Addiction
            screen_time = np.random.randint(1,4)
            social_media = np.random.randint(0,2)
            sleep_hours = round(np.random.uniform(8.0,9.5),1)

        elif base_addiction_level == 1:        # Low
            screen_time = np.random.randint(3,6)
            social_media = np.random.randint(1,3)
            sleep_hours = round(np.random.uniform(6.5,7.9),1)

        elif base_addiction_level == 2:        # Moderate
            screen_time = np.random.randint(5,9)
            social_media = np.random.randint(2,5)
            sleep_hours = round(np.random.uniform(5.0,6.4),1)

        elif base_addiction_level == 3:        # High
            screen_time = np.random.randint(8,13)
            social_media = np.random.randint(4,8)
            sleep_hours = round(np.random.uniform(3.5,4.9),1)

        else:                                 # Severe
            screen_time = np.random.randint(12,17)
            social_media = np.random.randint(6,12)
            sleep_hours = round(np.random.uniform(2.0,3.4),1)

        # Scale mapper
        def map_to_scale(level, noise=0.3):
            base = min(level,3)
            if np.random.random() < noise:
                base = max(0, min(3, base + np.random.choice([-1,1])))
            return base

        eye = map_to_scale(base_addiction_level)
        head = map_to_scale(base_addiction_level)
        neck = map_to_scale(base_addiction_level)
        anx = map_to_scale(base_addiction_level)

        row = {
            'screen_time_hours': screen_time,
            'sleep_hours': sleep_hours,
            'eye_strain': ['Never','Sometimes','Frequently','Always'][eye],
            'headaches': ['Never','Sometimes','Frequently','Always'][head],
            'neck_back_pain': ['Never','Sometimes','Frequently','Always'][neck],
            'anxiety_without_phone': ['Never','Sometimes','Frequently','Always'][anx],
            'social_media_hours': social_media,
            'avoid_activities': ['Never','Sometimes','Often','Always','Always'][base_addiction_level],
            'academic_performance': ['Excellent','Good','Declining','Poor','Poor'][base_addiction_level],
            'check_frequency': ['Few times','Hourly','Every 30min','Every 10min','Constantly'][base_addiction_level],
            'use_while_eating': ['Never','Sometimes','Often','Always'][map_to_scale(base_addiction_level)],
            'can_go_without_phone': ['Easily','With difficulty','Very difficult','Impossible','Impossible'][base_addiction_level],
            'productivity_decreased': ['No','Slightly','Moderately','Significantly','Severely'][base_addiction_level],
            'social_life': ['Very active','Active','Moderate','Limited','Isolated'][base_addiction_level],
            'use_before_sleeping': ['Never','Sometimes','Usually','Always'][map_to_scale(base_addiction_level)],
            'addiction_level': ['No Addiction','Low','Moderate','High','Severe'][base_addiction_level]
        }

        data.append(row)

    return pd.DataFrame(data)

# Generate & Save
df = generate_questionnaire_data()
df.to_csv("questionnaire_dataset.csv", index=False)

print(f"\n✓ Dataset created successfully with {len(df)} records")
print("✓ Saved as questionnaire_dataset.csv")
print("="*70)
