/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Shared helpers for the cpnxversa_100 hardware-free tests: a hand encoder for software APB
 * sequencer programs in the Hololink::Sequencer word layout, and the (address, value)
 * pairs that load one into shadow APB RAM the way Hololink::Sequencer::enable() does.
 */

#ifndef TESTS_HOLOLINK_MODULE_CORE_PCIE_TEST_SUPPORT_HPP
#define TESTS_HOLOLINK_MODULE_CORE_PCIE_TEST_SUPPORT_HPP

#include <cstdint>
#include <utility>
#include <vector>

#include "apb_sequencer.hpp"
#include "control_event_ring.hpp"
#include "pcie_hololink.hpp"

#include <hololink/core/hololink.hpp>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>

namespace cpnxversa_100_test {

/**
 * Records every control event a PcieHololink delivers, for the control-event tests: the
 * raw record through PcieHololink's observer hook (an "event" Call, the only way to see an
 * event with no listener callback, such as SW_EVENT) and then every AsyncEventListener
 * callback. attach() wires both.
 */
class RecordingAsyncEventListener : public hololink::Hololink::AsyncEventListener {
public:
    struct Call {
        std::string name; ///< "event", "gpio0", "gpio1", "sif0_frame_start", ...
        uint32_t interrupt_active; ///< only for "event"
        uint32_t state;
        uint64_t timestamp_s;
        uint32_t timestamp_ns;
        std::chrono::steady_clock::time_point at;
    };

    /// Register `listener` as both the control-event observer and an async event listener,
    /// so each record is recorded as "event" before its per-event callbacks.
    static std::shared_ptr<RecordingAsyncEventListener> attach(
        hololink::module::core_pcie::PcieHololink& hololink)
    {
        auto listener = std::make_shared<RecordingAsyncEventListener>();
        hololink.set_control_event_observer(
            [listener](const hololink::module::core_pcie::ControlEventRing::Record& record) {
                listener->on_record(record);
            });
        hololink.on_async_event(listener);
        return listener;
    }

    void on_record(const hololink::module::core_pcie::ControlEventRing::Record& record)
    {
        push("event", record.interrupt_active, record.interrupt_state, record.timestamp_s, record.timestamp_ns);
    }
    void on_gpio0_event(uint32_t state, uint64_t s, uint32_t ns) override { push("gpio0", 0, state, s, ns); }
    void on_gpio1_event(uint32_t state, uint64_t s, uint32_t ns) override { push("gpio1", 0, state, s, ns); }
    void on_sif0_frame_start_event(uint32_t state, uint64_t s, uint32_t ns) override { push("sif0_frame_start", 0, state, s, ns); }
    void on_sif0_frame_end_event(uint32_t state, uint64_t s, uint32_t ns) override { push("sif0_frame_end", 0, state, s, ns); }
    void on_sif1_frame_start_event(uint32_t state, uint64_t s, uint32_t ns) override { push("sif1_frame_start", 0, state, s, ns); }
    void on_sif1_frame_end_event(uint32_t state, uint64_t s, uint32_t ns) override { push("sif1_frame_end", 0, state, s, ns); }

    /// Block until at least `count` callbacks were recorded.
    bool wait_for(size_t count, std::chrono::milliseconds timeout)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, timeout, [&] { return calls_.size() >= count; });
    }
    std::vector<Call> calls() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return calls_;
    }
    /// Only the callbacks named `name`.
    std::vector<Call> calls(const std::string& name) const
    {
        std::vector<Call> matching;
        for (const Call& call : calls()) {
            if (call.name == name) {
                matching.push_back(call);
            }
        }
        return matching;
    }

private:
    void push(const char* name, uint32_t active, uint32_t state, uint64_t s, uint32_t ns)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        calls_.push_back(Call { name, active, state, s, ns, std::chrono::steady_clock::now() });
        cv_.notify_all();
    }
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Call> calls_;
};

using Pairs = std::vector<std::pair<uint32_t, uint32_t>>;

/// Default program location: the SW_EVENT sequencer's slot in APB RAM (hololink.cpp).
constexpr uint32_t PROGRAM_LOCATION = 0x2800;

// Hand-encode a program in the Hololink::Sequencer layout: command word first, then per
// command ADDR [DATA [DATA]]; 2 bits per op, LSB first.
struct Program {
    using ApbSequencer = hololink::module::core_pcie::ApbSequencer;

    std::vector<uint32_t> words { 0 };
    unsigned command_index { 0 };
    unsigned command_bit { 0 };

    void op(uint32_t code)
    {
        if (command_bit == 32) {
            command_index = words.size();
            words.push_back(0);
            command_bit = 0;
        }
        words[command_index] |= (code << command_bit);
        command_bit += 2;
    }
    void wr(uint32_t address, uint32_t value)
    {
        op(ApbSequencer::WR);
        words.push_back(address);
        words.push_back(value);
    }
    unsigned rd(uint32_t address, uint32_t initial = 0)
    {
        op(ApbSequencer::RD);
        words.push_back(address);
        words.push_back(initial);
        return words.size() - 1;
    }
    void poll(uint32_t address, uint32_t mask, uint32_t match)
    {
        op(ApbSequencer::POLL);
        words.push_back(address);
        words.push_back(match);
        words.push_back(mask);
    }
    void done()
    {
        op(ApbSequencer::RD);
        words.push_back(0xFFFFFFFF);
    }

    /// The writes that install this program at `location`: the words, the SW_EVENT vector
    /// table slot (configure_apb_event) and the APB interrupt enable.
    Pairs load_pairs(uint32_t location = PROGRAM_LOCATION) const
    {
        Pairs pairs;
        uint32_t address = location;
        for (uint32_t word : words) {
            pairs.emplace_back(address, word);
            address += 4;
        }
        pairs.emplace_back(ApbSequencer::SW_EVENT_VECTOR, location);
        pairs.emplace_back(0x224, 1u << ApbSequencer::SW_EVENT);
        return pairs;
    }
};

} // namespace cpnxversa_100_test

#endif /* TESTS_HOLOLINK_MODULE_CORE_PCIE_TEST_SUPPORT_HPP */
