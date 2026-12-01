// main.cpp
// --------
// Plagiarism Detection using String Algorithms (DAA Mini Project)
//
// Pure command-line tool -- no GUI. Run it, enter two file names, pick an
// algorithm, and it prints matching phrases, similarity %, characters
// compared, and execution time.
//
// Build:  g++ -std=c++17 -O2 -o plagiarism_detector main.cpp utils.cpp kmp.cpp rabin_karp.cpp lcs.cpp
// Run:    ./plagiarism_detector

#include <iostream>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdio>

#include "utils.h"
#include "kmp.h"
#include "rabin_karp.h"
#include "lcs.h"

// Trim leading/trailing whitespace so accidental spaces (common when
// typing or pasting into the console) don't cause "file not found" errors.
static std::string trim(const std::string &s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

struct Document {
    std::string text1, text2;
    std::vector<std::string> sentences1, sentences2;
    std::vector<std::string> words1, words2;
    int64_t totalChars;
};

static void printReport(const std::string &algoName,
                         const std::vector<std::string> &matchedItems,
                         double similarity,
                         int64_t charsCompared,
                         double elapsedSeconds,
                         const std::string &extra = "") {
    std::cout << "\n----------------------------------------\n";
    std::cout << "Algorithm: " << algoName << "\n";
    std::cout << "----------------------------------------\n";
    std::cout << "Matching phrases: " << matchedItems.size() << "\n";
    printf("Similarity: %.1f%%\n", similarity);
    std::cout << "Characters compared: " << charsCompared << "\n";
    if (!extra.empty()) {
        std::cout << extra << "\n";
    }
    std::cout << "Execution Time: " << formatMs(elapsedSeconds) << "\n";
    std::cout << "----------------------------------------\n";

    if (!matchedItems.empty()) {
        size_t showCount = std::min<size_t>(5, matchedItems.size());
        std::cout << "\nSample matched phrases (showing up to 5 of "
                  << matchedItems.size() << "):\n";
        for (size_t i = 0; i < showCount; i++) {
            std::string snippet = matchedItems[i];
            if (snippet.size() > 80) {
                snippet = snippet.substr(0, 77) + "...";
            }
            std::cout << "  " << (i + 1) << ". " << snippet << "\n";
        }
    }
    std::cout << std::endl;
}

static void runKMP(const Document &doc) {
    auto start = std::chrono::high_resolution_clock::now();
    auto result = kmpFindMatchingSentences(doc.sentences1, doc.text2);
    std::vector<std::string> matched = result.first;
    int64_t charsCompared = result.second;
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    double similarity = doc.sentences1.empty()
        ? 0.0
        : (static_cast<double>(matched.size()) / doc.sentences1.size() * 100.0);

    printReport("KMP", matched, similarity, charsCompared, elapsed);
}

static void runRabinKarp(const Document &doc) {
    auto start = std::chrono::high_resolution_clock::now();
    auto result = rabinKarpFindMatchingSentences(doc.sentences1, doc.text2);
    std::vector<std::string> matched = result.first;
    int64_t charsCompared = result.second;
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    double similarity = doc.sentences1.empty()
        ? 0.0
        : (static_cast<double>(matched.size()) / doc.sentences1.size() * 100.0);

    printReport("Rabin-Karp", matched, similarity, charsCompared, elapsed);
}

static void runLCS(const Document &doc) {
    auto start = std::chrono::high_resolution_clock::now();
    LcsResult result = lcsSimilarity(doc.words1, doc.words2);
    int lcsLength = std::get<0>(result);
    std::vector<std::string> phrases = std::get<1>(result);
    double similarity = std::get<2>(result);
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    std::string extra = "LCS Length (words): " + std::to_string(lcsLength);
    printReport("LCS (Dynamic Programming)", phrases, similarity, doc.totalChars, elapsed, extra);
}

static Document loadDocuments(const std::string &file1, const std::string &file2) {
    Document doc;
    std::string raw1 = readFile(file1);
    std::string raw2 = readFile(file2);

    doc.text1 = cleanText(raw1);
    doc.text2 = cleanText(raw2);

    doc.sentences1 = splitSentences(raw1);
    doc.sentences2 = splitSentences(raw2);

    doc.words1 = splitWords(raw1);
    doc.words2 = splitWords(raw2);

    doc.totalChars = static_cast<int64_t>(doc.text1.size()) + static_cast<int64_t>(doc.text2.size());

    return doc;
}

static void compareAll(const Document &doc) {
    std::cout << "\n========== RUNNING ALL ALGORITHMS FOR COMPARISON ==========\n";
    runKMP(doc);
    runRabinKarp(doc);
    runLCS(doc);
}


// ---------------------------------------------------------------
// Syllabus analysis 1 (Unit-III): recursion vs memoization vs DP
// ---------------------------------------------------------------
static void runSyllabusAnalysis(const Document &doc) {
    std::cout << "\n=== Unit-III: LCS by Recursion vs Memoization vs Bottom-up DP ===\n";
    std::cout << "Same answer every time; the work done is very different.\n\n";
    printf("%-6s %-16s %-10s %-14s %-10s %-10s %-10s\n",
           "Words", "Recursion calls", "Time(ms)", "Memo subprobs", "Time(ms)", "DP cells", "Time(ms)");

    const int sizes[] = {6, 8, 10, 12, 14};
    bool allSame = true;
    for (int k : sizes) {
        int n = std::min<int>(k, (int)doc.words1.size());
        int m = std::min<int>(k, (int)doc.words2.size());
        std::vector<std::string> a(doc.words1.begin(), doc.words1.begin() + n);
        std::vector<std::string> b(doc.words2.begin(), doc.words2.begin() + m);

        long long recCalls = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        int r1 = lcsRecursive(a, b, n, m, recCalls);
        auto t1 = std::chrono::high_resolution_clock::now();

        long long memoCalls = 0;
        std::vector<std::vector<int>> memo(n + 1, std::vector<int>(m + 1, -1));
        int r2 = lcsMemo(a, b, n, m, memo, memoCalls);
        auto t2 = std::chrono::high_resolution_clock::now();

        auto dp = lcsDP(a, b);
        int r3 = dp[n][m];
        auto t3 = std::chrono::high_resolution_clock::now();

        if (r1 != r2 || r2 != r3) allSame = false;
        printf("%-6d %-16lld %-10.3f %-14lld %-10.3f %-10d %-10.3f\n", n, recCalls,
               std::chrono::duration<double>(t1 - t0).count() * 1000.0, memoCalls,
               std::chrono::duration<double>(t2 - t1).count() * 1000.0, n * m,
               std::chrono::duration<double>(t3 - t2).count() * 1000.0);
    }
    std::cout << "\n" << (allSame ? "All three methods gave the same LCS length." : "WARNING: results differ!") << "\n";
    std::cout << "Recursion re-solves the same subproblems (overlapping subproblems).\n";
    std::cout << "DP solves each subproblem once: O(n*m) instead of exponential.\n\n";
}

// ---------------------------------------------------------------
// Syllabus analysis 2 (Unit-I): empirical time growth when input doubles
// ---------------------------------------------------------------
static std::string repeatText(const std::string &t, int times) {
    std::string r;
    for (int i = 0; i < times; i++) { if (i) r += ' '; r += t; }
    return r;
}

static void runTimingAnalysis(const Document &doc) {
    std::cout << "\n=== Unit-I: Empirical time analysis (input doubled each row) ===\n";
    std::cout << "KMP / Rabin-Karp: time to search ONE sentence in the text (average of 500 runs).\n";
    std::cout << "LCS: time to run the full word-level DP on both documents.\n\n";
    printf("%-6s %-11s %-8s %-12s %-14s %-10s\n", "Scale", "Text chars", "Words", "KMP(ms)", "RabinKarp(ms)", "LCS(ms)");

    if (doc.sentences1.empty()) { std::cout << "No sentences to search.\n"; return; }
    const std::string pattern = doc.sentences1[0];
    const int scales[] = {1, 2, 4, 8, 16};
    const int R = 500;
    volatile size_t sink = 0;
    double tk[5], tr[5], tl[5];
    int idx = 0;

    // warm-up so the first timed row is not distorted by cold caches
    {
        std::string warm = repeatText(doc.text2, 4);
        for (int i = 0; i < 3000; i++) { sink += kmpSearch(warm, pattern).size(); sink += rabinKarpSearch(warm, pattern).size(); }
    }

    for (int sc : scales) {
        std::string text = repeatText(doc.text2, sc);
        std::vector<std::string> w1, w2;
        for (int i = 0; i < sc; i++) {
            w1.insert(w1.end(), doc.words1.begin(), doc.words1.end());
            w2.insert(w2.end(), doc.words2.begin(), doc.words2.end());
        }

        auto a0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < R; i++) sink += kmpSearch(text, pattern).size();
        auto a1 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < R; i++) sink += rabinKarpSearch(text, pattern).size();
        auto a2 = std::chrono::high_resolution_clock::now();
        int reps = std::max(1, 64 / (sc * sc));
        for (int i = 0; i < reps; i++) sink += lcsDP(w1, w2).size();
        auto a3 = std::chrono::high_resolution_clock::now();

        tk[idx] = std::chrono::duration<double>(a1 - a0).count() * 1000.0 / R;
        tr[idx] = std::chrono::duration<double>(a2 - a1).count() * 1000.0 / R;
        tl[idx] = std::chrono::duration<double>(a3 - a2).count() * 1000.0 / reps;
        printf("%-6d %-11d %-8d %-12.4f %-14.4f %-10.3f\n", sc, (int)text.size(), (int)w1.size(), tk[idx], tr[idx], tl[idx]);
        idx++;
    }
    double gk = 0, gr = 0, gl = 0;
    for (int i = 1; i < 5; i++) { gk += tk[i] / tk[i - 1]; gr += tr[i] / tr[i - 1]; gl += tl[i] / tl[i - 1]; }
    printf("\nAverage growth each time the input doubles:\n");
    printf("  KMP: x%.2f   Rabin-Karp: x%.2f   LCS: x%.2f\n", gk / 4, gr / 4, gl / 4);
    std::cout << "Theory: about x2 for O(n+m) and about x4 for O(n*m).\n\n";
}

int main() {
    std::cout << "==================================================\n";
    std::cout << " PLAGIARISM DETECTION USING STRING ALGORITHMS\n";
    std::cout << " (DAA Mini Project - C++)\n";
    std::cout << "==================================================\n";

    std::string file1, file2;
    std::cout << "Enter file 1 (e.g. assignment1.txt): ";
    std::getline(std::cin, file1);
    file1 = trim(file1);
    std::cout << "Enter file 2 (e.g. assignment2.txt): ";
    std::getline(std::cin, file2);
    file2 = trim(file2);

    Document doc;
    try {
        doc = loadDocuments(file1, file2);
    } catch (const std::exception &e) {
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }

    if (doc.sentences1.empty()) {
        std::cerr << "\nDocument 1 has no detectable sentences. Check the file content.\n";
        return 1;
    }

    std::cout << "\nChoose algorithm:\n";
    std::cout << "1. KMP\n";
    std::cout << "2. Rabin-Karp\n";
    std::cout << "3. LCS (Dynamic Programming)\n";
    std::cout << "4. Compare all three\n";
    std::cout << "5. Syllabus analysis: Recursion vs Memoization vs DP (Unit-III)\n";
    std::cout << "6. Syllabus analysis: Time growth when input doubles (Unit-I)\n";
    std::cout << "Enter choice (1-6): ";

    std::string choice;
    std::getline(std::cin, choice);
    choice = trim(choice);

    if (choice == "1") {
        runKMP(doc);
    } else if (choice == "2") {
        runRabinKarp(doc);
    } else if (choice == "3") {
        runLCS(doc);
    } else if (choice == "4") {
        compareAll(doc);
    } else if (choice == "5") {
        runSyllabusAnalysis(doc);
    } else if (choice == "6") {
        runTimingAnalysis(doc);
    } else {
        std::cerr << "Invalid choice. Please run the program again and enter 1-6.\n";
        return 1;
    }

    return 0;
}
