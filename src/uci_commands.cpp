#include "uci_commands.h"
#include "defs.h"
#include "perft.h"
#include <iostream>
#include <thread>
#include <climits>
#include "transpositionTable.h"
#if defined(__ANDROID__)
#include <pthread.h>
#include <memory>
#endif



void startPosMoves(Board &b, std::string moves);


#if defined(__ANDROID__)
namespace {
struct AndroidSearchThreadArgs {
    Search* search;
    Board* board;
    int depth;
    int nodes;
    int wtime;
    int btime;
    int winc;
    int binc;
    int movesToGo;
    bool analysis;
};

void* RunAndroidSearch(void* opaque) {
    std::unique_ptr<AndroidSearchThreadArgs> args(static_cast<AndroidSearchThreadArgs*>(opaque));
    args->search->beginSearch(*args->board, args->depth, args->nodes,
                              args->wtime, args->btime, args->winc,
                              args->binc, args->movesToGo, args->analysis);
    return nullptr;
}

bool StartAndroidSearch(Search& search, Board& board, int depth, int nodes,
                        int wtime, int btime, int winc, int binc,
                        int movesToGo, bool analysis) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return false;

    constexpr size_t androidSearchStackBytes = 4U * 1024U * 1024U;
    int attrResult = pthread_attr_setstacksize(&attr, androidSearchStackBytes);
    if (attrResult != 0) {
        pthread_attr_destroy(&attr);
        return false;
    }

    auto* args = new AndroidSearchThreadArgs{
        &search, &board, depth, nodes, wtime, btime, winc, binc, movesToGo, analysis
    };
    pthread_t thread;
    int createResult = pthread_create(&thread, &attr, RunAndroidSearch, args);
    pthread_attr_destroy(&attr);
    if (createResult != 0) {
        delete args;
        return false;
    }
    pthread_detach(thread);
    return true;
}
} // namespace
#endif




void StartCommand::execute() {
    std::cout << ENGINE_NAME << " " << ENGINE_VERSION << " UCI chess engine by " << AUTHOR << std::endl;
}



void UCICommand::execute() {
    std::cout << "id name " << ENGINE_NAME << " " << ENGINE_VERSION << std::endl;
    std::cout << "id author  " << AUTHOR << std::endl << std::endl;

    options->printAllOptions();

    std::cout << "uciok" << std::endl;
}



void ReadyCommand::execute() {
    std::cout << "readyok" << std::endl;
}


void NewGameCommand::execute() {
    THREAD::ResetHistories();
    THREAD::InitKillers();
    THREAD::InitCounterMoves();
    THREAD::ClearData();
    TT::clearHashTable();
}



void GoCommand::execute() {
#if !defined(__ANDROID__)
    std::thread thr;
#endif
    int wtime = INT_MAX;
    int btime = INT_MAX;
    int winc = 0;
    int binc = 0;
    int movestogo = 0;
    int depth = 99;
    int nodes = -1;
    int perft = -1;
    bool analysis = false;

    if (command == "go infinite") {
        analysis = true;
    }
    else {
        for (auto param : params->getParameters(command)) {
            if (param.name == "movetime") {
                wtime = btime = param.val;
            }
            else if (param.name == "wtime") {
                wtime = std::max(1, param.val);
            }
            else if (param.name == "btime") {
                btime = std::max(1, param.val);
            }
            else if (param.name == "winc") {
                winc = param.val;
            }
            else if (param.name == "binc") {
                binc = param.val;
            }
            else if (param.name == "movestogo") {
                movestogo = param.val;
            }
            else if (param.name == "depth") {
                analysis = true;
                depth = param.val;
            }
            else if (param.name == "nodes") {
                analysis = true;
                nodes = param.val;
            }
            else if (param.name == "perft") {
                perft = param.val;
            }
        }
    }

    if (perft >= 0) {
        Perft(b, perft);
    }
    else {
#if defined(__ANDROID__)
        if (!StartAndroidSearch(s, b, depth, nodes, wtime, btime, winc, binc, movestogo, analysis)) {
            std::cerr << "info string error: failed to create Android search thread with 4 MiB stack" << std::endl;
        }
#else
        thr = std::thread(&Search::beginSearch, &s, std::ref(b), depth, nodes, wtime, btime, winc, binc, movestogo, analysis);
        thr.detach();
#endif
    }
    
}



void PositionCommand::execute() {
    // Reset postion to starting position
    if (command == "position startpos") {
        BITBOARD::reset(b);
    }

    // Make all moves in the list
    else if (command.substr(0, 24) == "position startpos moves ") {
        BITBOARD::reset(b);
        startPosMoves(b, command.substr(24, command.size() - 24));
    }

    // Set position to FEN position
    else if (command.substr(0, 13) == "position fen ") {
        BITBOARD::reset(b);
        size_t indexMoves = command.find("moves ");
        BITBOARD::setPosFen(b.state, b.acc, command.substr(13, indexMoves));

        if (indexMoves != std::string::npos) {
            startPosMoves(b, command.substr(indexMoves, command.size() - indexMoves));
        }
    }
}



void startPosMoves(Board &b, std::string moves) {

    // Make all the moves.
    while (moves.find(' ') != std::string::npos) {

        MOVE move;
        MoveList moveList;

        MOVE_GEN::generate_all_moves(moveList, b.state);
        while (moveList.get_next_move(move)) {
            if (get_move_from(move) == TO_NUM[moves.substr(0, 2)] && get_move_to(move) == TO_NUM[moves.substr(2, 2)]) {
                if (moves.substr(4, 1) == "q") {
                    if ((move & MOVE_FLAGS) != QUEEN_PROMOTION_FLAG && (move & MOVE_FLAGS) != QUEEN_PROMOTION_CAPTURE_FLAG) {
                        continue;
                    }
                }
                else if (moves.substr(4, 1) == "r"){
                    if ((move & MOVE_FLAGS) != ROOK_PROMOTION_FLAG && (move & MOVE_FLAGS) != ROOK_PROMOTION_CAPTURE_FLAG) {
                        continue;
                    }
                }
                else if (moves.substr(4, 1) == "b"){
                    if ((move & MOVE_FLAGS) != BISHOP_PROMOTION_FLAG && (move & MOVE_FLAGS) != BISHOP_PROMOTION_CAPTURE_FLAG) {
                        continue;
                    }
                }
                else if (moves.substr(4, 1) == "n"){
                    if ((move & MOVE_FLAGS) != KNIGHT_PROMOTION_FLAG && (move & MOVE_FLAGS) != KNIGHT_PROMOTION_CAPTURE_FLAG) {
                        continue;
                    }
                }
                BITBOARD::make_move(b, move);
                break;
            }
        }

        moves = moves.erase(0, moves.find(' ') + 1);
    }

    // If only one more move in the list
    if (moves.find(' ') == std::string::npos && (moves.size() >= 4)) {
        MOVE move;
        MoveList moveList;
        MOVE_GEN::generate_all_moves(moveList, b.state);
        while (moveList.get_next_move(move)) {
            if (get_move_from(move) == TO_NUM[moves.substr(0, 2)] && get_move_to(move) == TO_NUM[moves.substr(2, 2)]) {
                if (moves.size() >= 5) {
                    if (moves.substr(4, 1) == "q") {
                        if ((move & MOVE_FLAGS) != QUEEN_PROMOTION_FLAG && (move & MOVE_FLAGS) != QUEEN_PROMOTION_CAPTURE_FLAG) {
                            continue;
                        }
                    }
                    else if (moves.substr(4, 1) == "r"){
                        if ((move & MOVE_FLAGS) != ROOK_PROMOTION_FLAG && (move & MOVE_FLAGS) != ROOK_PROMOTION_CAPTURE_FLAG) {
                            continue;
                        }
                    }
                    else if (moves.substr(4, 1) == "b"){
                        if ((move & MOVE_FLAGS) != BISHOP_PROMOTION_FLAG && (move & MOVE_FLAGS) != BISHOP_PROMOTION_CAPTURE_FLAG) {
                            continue;
                        }
                    }
                    else if (moves.substr(4, 1) == "n"){
                        if ((move & MOVE_FLAGS) != KNIGHT_PROMOTION_FLAG && (move & MOVE_FLAGS) != KNIGHT_PROMOTION_CAPTURE_FLAG) {
                            continue;
                        }
                    }
                }
                BITBOARD::make_move(b, move);
                break;
            }
        }
    }

}