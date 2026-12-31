// SPDX-License-Identifier: Apache-2.0
// Adapted from CellShard (9f0a57f) for arrayviews.
#include <arrayviews/selection.hh>

#include <algorithm>
#include <initializer_list>
#include <stdio.h>
#include <stdlib.h>

namespace {
using namespace arrayviews;

void require(bool ok, const char *why) {
    if (!ok) { fprintf(stderr, "%s\n",why); exit(1); }
}

void compose() {
    const size_t p[]{7,1,7,0,9}, q[]{2,0,4,0};
    Selection axes[]{{5,0,2},{5,9,2,true},{5,2,0},{5,0,1,false,p}};
    Selection children[]{{},{2,2,2},{3,4,2,true},{2,4,0},{4,0,1,false,q}};
    size_t work[4];
    for (auto a : axes) for (auto b : children) {
        Selection c{};
        require(compose_selection(a,b,work,4,&c) && c.count == b.count,"compose");
        require((c.positions != nullptr) == bool(b.count && (a.positions || b.positions)),"scratch");
        for (size_t j = 0; j < c.count; ++j) require(c.index(j) == a.index(b.index(j)),"composition order");
    }
    Selection out{13};
    require(!compose_selection(axes[3],children[4],work,3,&out) && out.count == 13,"short workspace");
    require(!compose_selection(axes[0],{2,4,SIZE_MAX},nullptr,0,&out) && out.count == 13,"step overflow");
    require(!selection_fits({3,1,1,true},7) && !selection_fits(axes[3],9),"bounds");
    require(selection_fits({SIZE_MAX,0,0},1) && selection_fits({},0),"broadcast and empty");
}

void lookups() {
    const size_t p[]{4,1,4,4,0,1,6};
    const Selection axes[]{{7},{},{4,6,2,true},{5,2,0},{7,0,1,false,p}};
    const size_t extents[]{8,250,SIZE_MAX};
    size_t work[16];
    for (auto s : axes) for (size_t extent : extents) {
        const size_t words = lookup_words(extent,s);
        require(words == (s.positions ? extent == 8 ? 15 : 14 : 0),"lookup budget");
        for (size_t capacity : {size_t(0),words}) {
            MinorLookup lookup{};
            require(prepare_lookup(extent,s,work,capacity,&lookup),"prepare");
            for (size_t key = 0; key < 9; ++key) {
                size_t next = 0;
                lookup.each(key,[&](size_t j) {
                    while (next < s.count && s.index(next) != key) ++next;
                    require(next < s.count && next++ == j,"lookup occurrence order");
                });
                for (; next < s.count; ++next) require(s.index(next) != key,"missing occurrence");
            }
        }
    }
    MinorLookup out{};
    require(prepare_lookup(SIZE_MAX,{1,0,1,false,p},work,2,&out),"one bucket");
    size_t hits = 0;
    for (size_t j = 0; j < 8; ++j) out.each(j,[&](size_t i) {
        require(j == p[0] && i == 0,"single key");
        ++hits;
    });
    require(hits == 1,"one match");
    require(!prepare_lookup(4,axes[4],work,16,&out),"invalid minor");
    require(lookup_words(SIZE_MAX,{SIZE_MAX,0,1,false,p}) == SIZE_MAX,"scratch overflow");
}

// Every odd or even segment length, including misses, a nonzero starting
// offset, reversed requests, and a scalar tail after four-way probes.
void panels() {
    for (size_t n = 0; n < 257; ++n) {
        size_t hits = 0;
        const auto read = [&](size_t i) {
            require(i >= 7 && i-7 < n,"probe bounds");
            return 2*(i-7)+1;
        };
        const auto panel = [=](size_t j) { return 2*n+2-j; };
        const auto emit = [&](size_t j, size_t i) {
            require(i == n+6-hits && panel(j) == read(i),"panel order");
            ++hits;
            return true;
        };
        require(project_sorted(7,7+n,read,2*n+3,panel,emit) && hits == n,"panel count");
        hits = 0;
        const auto repeated = [](size_t j) { return j/2; };
        const auto matching = [&](size_t j, size_t i) {
            require(i == 7+hits/2 && repeated(j) == read(i),"merge order");
            ++hits;
            return true;
        };
        require(project_sorted(7,7+n,read,4*n+3,repeated,matching) && hits == 2*n,"merge count");
    }
}

} // namespace

int main() {
    compose();
    lookups();
    panels();
}
