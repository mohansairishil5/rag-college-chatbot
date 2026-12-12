
import pandas as pd
from pathlib import Path

# College FAQ Knowledge Base
records = [
    # Admissions (8)
    ("Admissions", "What is the admission process?", "Students must submit an application and complete the eligibility verification process."),
    ("Admissions", "What documents are required for admission?", "Students should provide academic certificates, identification proof, photographs, and application documents."),
    ("Admissions", "Can I apply for admission online?", "Applications can be submitted through the college admission portal."),
    ("Admissions", "Is there an eligibility requirement?", "Applicants must satisfy the academic eligibility criteria for their selected course."),
    ("Admissions", "Can students apply before receiving final results?", "Students may apply provisionally if the college application process permits it."),
    ("Admissions", "How can I check my admission status?", "Students can check their application status through the admission portal."),
    ("Admissions", "Is an entrance examination required?", "Some programs may require an entrance examination as part of the admission process."),
    ("Admissions", "Can I change my selected course?", "Course changes are subject to seat availability and approval from the admissions department."),

    # Courses (8)
    ("Courses", "What courses are available?", "The college offers undergraduate and postgraduate programs in selected academic disciplines."),
    ("Courses", "What is the duration of an undergraduate course?", "The duration depends on the selected program and its academic regulations."),
    ("Courses", "Are computer science courses available?", "Computer science-related subjects are offered in relevant academic programs."),
    ("Courses", "Are practical classes conducted?", "Practical sessions are conducted for courses that include laboratory or project components."),
    ("Courses", "Can students choose elective subjects?", "Elective subjects are available according to the curriculum and department guidelines."),
    ("Courses", "Is project work included in courses?", "Some programs include projects as part of their academic curriculum."),
    ("Courses", "Are internships part of the curriculum?", "Internship opportunities may be included depending on the program requirements."),
    ("Courses", "Where can I find the course syllabus?", "Students can obtain their syllabus from the respective department or academic portal."),

    # Fees (8)
    ("Fees", "How can I pay my tuition fees?", "Students can pay tuition fees through the payment methods provided by the college."),
    ("Fees", "Can I pay fees online?", "Online fee payment is available through the college payment portal if enabled."),
    ("Fees", "Are tuition fees the same for every course?", "Tuition fees may vary depending on the selected course and program."),
    ("Fees", "Can I pay fees in installments?", "Installment payment options are subject to the college fee policy."),
    ("Fees", "Where can I get a fee receipt?", "Students can download or collect their fee receipts through the accounts department or payment portal."),
    ("Fees", "What should I do if my fee payment fails?", "Students should contact the accounts department with their payment transaction details."),
    ("Fees", "Are examination fees separate?", "Examination fees may be charged separately according to academic regulations."),
    ("Fees", "Can I request a fee refund?", "Refund requests are processed according to the college refund policy."),

    # Scholarships (7)
    ("Scholarships", "Does the college provide scholarships?", "Eligible students may apply for scholarships subject to available schemes and conditions."),
    ("Scholarships", "Who is eligible for scholarships?", "Eligibility depends on the scholarship scheme and its academic or financial criteria."),
    ("Scholarships", "How can I apply for a scholarship?", "Students should submit the required application and supporting documents through the designated process."),
    ("Scholarships", "Are merit-based scholarships available?", "Merit-based scholarship opportunities may be available under applicable schemes."),
    ("Scholarships", "Which documents are needed for scholarships?", "Required documents may include academic records, income certificates, identification, and application forms."),
    ("Scholarships", "Can I apply for multiple scholarships?", "Applications for multiple scholarships depend on the rules of each scholarship scheme."),
    ("Scholarships", "How can I check my scholarship status?", "Students can check their application status through the relevant scholarship portal or office."),

    # Examinations (7)
    ("Examinations", "How can I find the examination timetable?", "The examination timetable is published through the academic portal or department notice board."),
    ("Examinations", "Where can I get my examination results?", "Students can access examination results through the student portal."),
    ("Examinations", "What happens if I miss an examination?", "Students should contact the examination department and follow the applicable examination regulations."),
    ("Examinations", "Are internal assessments conducted?", "Internal assessments are conducted according to the academic regulations of the program."),
    ("Examinations", "How can I apply for revaluation?", "Students can submit a revaluation request through the examination department within the announced deadline."),
    ("Examinations", "Can I obtain a duplicate marksheet?", "Students should contact the examination department to request a duplicate marksheet."),
    ("Examinations", "Are practical examinations conducted?", "Practical examinations are conducted for subjects that include practical components."),

    # Attendance (7)
    ("Attendance", "Is attendance mandatory?", "Students are expected to attend classes according to the college attendance regulations."),
    ("Attendance", "How can I check my attendance?", "Students can check attendance records through the student portal or department."),
    ("Attendance", "How do I report an absence?", "Students should inform their department or class coordinator about an absence."),
    ("Attendance", "Can medical leave be considered?", "Medical leave requests require supporting documents and approval under college policy."),
    ("Attendance", "Who should I contact about attendance errors?", "Students should contact their class coordinator or department office."),
    ("Attendance", "Does attendance affect examination eligibility?", "Examination eligibility may depend on meeting the required attendance criteria."),
    ("Attendance", "Can attendance records be corrected?", "Students can request corrections from the department if they identify an attendance error."),

    # Hostel (7)
    ("Hostel", "Does the college provide hostel facilities?", "Hostel accommodation is available subject to capacity and allocation policies."),
    ("Hostel", "How can I apply for hostel accommodation?", "Students can submit a hostel application through the hostel administration office."),
    ("Hostel", "Are separate hostel facilities available?", "Hostel accommodation arrangements depend on the facilities provided by the college."),
    ("Hostel", "Are meals provided in the hostel?", "Meal arrangements are managed according to the hostel facilities and rules."),
    ("Hostel", "Whom should I contact for hostel complaints?", "Students should contact the hostel warden or hostel administration office."),
    ("Hostel", "Are visitors allowed in the hostel?", "Visitor access is subject to hostel rules and permitted visiting hours."),
    ("Hostel", "Can I leave the hostel during weekends?", "Students must follow hostel permission and sign-out procedures."),

    # Placements (8)
    ("Placements", "Does the college have a placement cell?", "The college has a placement support function to coordinate career-related activities."),
    ("Placements", "How can I register for placements?", "Eligible students can register through the placement cell according to its instructions."),
    ("Placements", "Are technical training sessions provided?", "Career preparation activities may include technical training and skill development sessions."),
    ("Placements", "Are mock interviews conducted?", "Mock interview sessions may be organized to help students prepare for recruitment."),
    ("Placements", "Can final-year students participate in placements?", "Final-year students may participate if they satisfy the eligibility requirements."),
    ("Placements", "Are internships supported by the placement cell?", "The placement cell may share internship opportunities with eligible students."),
    ("Placements", "How can I know about placement drives?", "Students can follow placement cell announcements and official communication channels."),
    ("Placements", "Does the college guarantee job placement?", "Job placement is not guaranteed; selection depends on employer requirements and student performance.")
]

# Convert records into a DataFrame
columns = ["category", "question", "answer"]
df = pd.DataFrame(records, columns=columns)

# Add unique IDs
df.insert(0, "id", [f"FAQ{i:03d}" for i in range(1, len(df) + 1)])

# Add source information
df["source"] = "Sample College FAQ Knowledge Base"

# Save dataset
output_path = Path(__file__).resolve().parent.parent / "data" / "college_faq.csv"
df.to_csv(output_path, index=False, encoding="utf-8")

print("Dataset created successfully!")
print(f"Total records: {len(df)}")
print(f"Saved location: {output_path}")
print("\nCategory distribution:")
print(df["category"].value_counts())
print("\nFirst five records:")
print(df.head())
